# -*- coding: utf-8 -*-
import json
import sys
from pathlib import Path
import requests
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.functions import col, current_timestamp, trim
from google.cloud import bigquery
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# إضافة جذر المشروع (dummyjson-e2e-medallion-pipeline) لاستيراد bq_loader.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bq_loader import load_layer_to_bigquery

# ==========================================
# 1. Export Data From Api
# ==========================================
spark = SparkSession.builder \
    .appName("CommentsAPItoSpark") \
    .getOrCreate()

url = 'https://dummyjson.com/comments'

# إعداد استراتيجية إعادة المحاولة في حال بطء الشبكة أو أخطاء الخادم المؤقتة
retry_strategy = Retry(
    total=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry_strategy)

http = requests.Session()
http.mount("https://", adapter)
http.mount("http://", adapter)

try:
    response = http.get(url, timeout=(10,45))
    response.raise_for_status()

    json_data = response.json()
    comments_list = json_data.get("comments", [])

    json_strings = [json.dumps(item) for item in comments_list]
    rdd = spark.sparkContext.parallelize(json_strings)
    raw_df = spark.read.json(rdd)
except Exception as e:
    raise RuntimeError(f"Failed to fetch comments data from API after retries: {e}")
finally:
    http.close()

raw_df.printSchema()
raw_df.show(5)

project_id = "dummyjson-e2e-pipeline"
client = bigquery.Client(project=project_id)

# ==========================================
# 2. Bronze Layer
# ==========================================
# Unpacking internal dictionaries
df_bronze = raw_df.select(
    F.col('id'),
    F.col('body'),
    F.col('postId'),
    F.col('likes'),
    F.col('user.fullName').alias('user_fullName'),
    F.col('user.id').alias('user_id'),
    F.col('user.username').alias('user_username')
)

# إضافة ختم زمن البرونز وإنشاء المفتاح البديل بـ التاريخ اليومي الثابت (YYYY-MM-DD)
df_bronze = df_bronze.withColumn("bronze_loaded_at", current_timestamp())
df_bronze = df_bronze.withColumn(
    'comment_id',
    F.concat(
        F.col("id").cast("string"),
        F.lit("_"),
        F.date_format(F.col("bronze_loaded_at"), "yyyy-MM-dd")
    )
)

load_layer_to_bigquery(
    client=client,
    project_id=project_id,
    layer="bronze",
    table_name="comments",
    df=df_bronze,
    dedup_col="comment_id",
)

# ==========================================
# 3. Cleaning Stage & Silver Layer
# ==========================================
# الفلترة الأولية على نفس df_bronze
df_silver = df_bronze.filter(
    (col('id').isNotNull()) &
    (col('id') > 0) &
    (col('postId').isNotNull()) &
    (col('postId') > 0)
)

# تنظيف المسافات والأسماء
text_column_names = ['user_fullName', 'user_username']
for name in text_column_names:
    df_silver = df_silver.withColumn(
        name, trim(F.initcap(F.regexp_replace(F.col(name), r"\s+", " ")))
    )

df_silver = df_silver.withColumn(
    'body', trim(F.regexp_replace(F.col('body'), r"\s+", " "))
)

# إضافة Engagment Tier
df_silver = df_silver.withColumn(
    'engagement_tier',
    F.when(F.col('likes') >= 8, F.lit('High Engagement'))
     .when(F.col('likes') >= 3, F.lit('Moderate'))
     .otherwise(F.lit('Low'))
)

# ختم زمن السيلفر
df_silver = df_silver.withColumn("silver_loaded_at", current_timestamp())

load_layer_to_bigquery(
    client=client,
    project_id=project_id,
    layer="silver",
    table_name="comments",
    df=df_silver,
    dedup_col="comment_id",
)

# ==========================================
# 4. Gold Layer (Star Schema Model)
# ==========================================
# نقل البيانات المنظفة بالكامل إلى الجولد
df_gold = df_silver.withColumn('gold_loaded_at', current_timestamp())

# Fact / Main Comments Dimension Table
dim_comments = df_gold.select([
    'comment_id',
    'id',
    'body',
    'postId',
    'likes',
    'engagement_tier',
    'gold_loaded_at',
    'silver_loaded_at',
    'bronze_loaded_at'
])

# Dimension Users Table for Comments
# إنشاء مفتاح بديل يومي للمستخدم لتسهيل الربط السريع
df_gold = df_gold.withColumn(
    'user_comment_surrogate_id',
    F.concat(
        F.col("user_id").cast("string"),
        F.lit("_"),
        F.date_format(F.col("bronze_loaded_at"), "yyyy-MM-dd")
    )
)

dim_comments_users = df_gold.select([
    'user_comment_surrogate_id',
    'comment_id',
    'user_id',
    'user_fullName',
    'user_username',
    'gold_loaded_at',
    'silver_loaded_at',
    'bronze_loaded_at'
]).distinct()

gold_tables = {
    'dim_comments': (dim_comments, 'comment_id'),
    'dim_comments_users': (dim_comments_users, 'user_comment_surrogate_id'),
}

for table_name, (df_table, dedup_key) in gold_tables.items():
    load_layer_to_bigquery(
        client=client,
        project_id=project_id,
        layer="gold",
        table_name=table_name,
        df=df_table,
        dedup_col=dedup_key,
    )
