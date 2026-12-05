# -*- coding: utf-8 -*-
import json
import sys
from pathlib import Path
import requests
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.functions import col, current_timestamp, trim, lit
from google.cloud import bigquery
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# إضافة جذر المشروع (dummyjson-e2e-medallion-pipeline) لاستيراد bq_loader.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bq_loader import load_layer_to_bigquery

# ==========================================
# 1. Export Data From API
# ==========================================
spark = SparkSession.builder \
    .appName("CartsAPItoSpark") \
    .getOrCreate()

url = 'https://dummyjson.com/carts'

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
    response = http.get(url, timeout=20)
    response.raise_for_status()

    json_data = response.json()
    carts_list = json_data.get("carts", [])

    json_strings = [json.dumps(item) for item in carts_list]
    rdd = spark.sparkContext.parallelize(json_strings)
    raw_df = spark.read.json(rdd)
except Exception as e:
    raise RuntimeError(f"Failed to fetch carts data from API after retries: {e}")
finally:
    http.close()

raw_df.printSchema()

project_id = "dummyjson-e2e-pipeline"
client = bigquery.Client(project=project_id)

# ==========================================
# 2. Bronze Layer
# ==========================================
# Unpacking internal dictionaries and lists
df_bronze = raw_df.select(
    "id",
    "userId",
    "total",
    "discountedTotal",
    "totalProducts",
    "totalQuantity",
    F.explode("products").alias("product")
).select(
    F.col("id").alias("cart_id"),
    F.col("userId"),
    F.col("total"),
    F.col("discountedTotal"),
    F.col("totalProducts"),
    F.col("totalQuantity"),

    # Unpacking product columns
    F.col("product.id").alias("product_id"),
    F.col("product.title").alias("product_title"),
    F.col("product.price").alias("product_price"),
    F.col("product.quantity").alias("product_quantity"),
    F.col("product.total").alias("product_total_price"),
    F.col("product.discountPercentage").alias("product_discount_percentage"),
    F.col("product.discountedTotal").alias("product_discounted_total"),
    F.col("product.thumbnail").alias("product_thumbnail")
)

# إضافة وختم تاريخ البرونز (YYYY-MM-DD)
df_bronze = df_bronze.withColumn('bronze_loaded_at', current_timestamp())

# تكوين مفتاح فريد سليم للبند (Cart_ID + Product_ID + Date)
df_bronze = df_bronze.withColumn(
    'order_id',
    F.concat(
        F.col("cart_id").cast("string"),
        F.lit("_"),
        F.col("product_id").cast("string"),
        F.lit("_"),
        F.date_format(F.col("bronze_loaded_at"), "yyyy-MM-dd")
    )
)

load_layer_to_bigquery(
    client=client,
    project_id=project_id,
    layer="bronze",
    table_name="orders",
    df=df_bronze,
    dedup_col="order_id",
)

# ==========================================
# 3. Cleaning Stage & Silver Layer
# ==========================================
# تنظيف المسافات والروابط النصية
df_silver = df_bronze.withColumn('product_title', trim(F.regexp_replace(F.col('product_title'), r"\s+", " ")))
df_silver = df_silver.withColumn('product_title', F.initcap(F.col("product_title")))

df_silver = df_silver.withColumn('product_thumbnail', trim(F.regexp_replace(F.col('product_thumbnail'), r"\s+", " ")))
df_silver = df_silver.withColumn(
    "product_thumbnail",
    F.when(F.col("product_thumbnail").rlike("^https?://"), F.col("product_thumbnail"))
     .otherwise(F.lit("https://via.placeholder.com/150"))
)

# الفلترة الآمنة للمعرفات والأرقام
df_silver = df_silver.filter(
    (F.col("cart_id").isNotNull()) & (F.col("cart_id") > 0) &
    (F.col("userId").isNotNull()) & (F.col("userId") > 0) &
    (F.col("product_id").isNotNull()) & (F.col("product_id") > 0)
)

df_silver = df_silver.filter(
    (F.col('total') > 0) &
    ((F.col('discountedTotal') >= 0)) &
    (F.col('totalProducts') > 0) &
    (F.col('totalQuantity') > 0) &
    (F.col('product_price') > 0) &
    (F.col('product_quantity') > 0) &
    (F.col('product_total_price') > 0) &
    (F.coalesce(F.col("product_discount_percentage"), F.lit(0.0)).between(0, 100)) &
    (F.col('product_discounted_total') >= 0)
)

# تقريب القيم الرقمية
numeric_cols = ['total', 'product_total_price', 'discountedTotal', 'product_price', 'product_quantity', 'product_discount_percentage', 'product_discounted_total']
for name in numeric_cols:
    df_silver = df_silver.withColumn(name, F.round(F.col(name), 2))

# Add calculation_audit_status
df_silver = df_silver.withColumn(
    "calculation_audit_status",
    F.when(
        F.abs((F.col("product_price") * F.col("product_quantity")) - F.col("product_total_price")) >= 0.05,
        F.lit("ERROR: Product Total Price Mismatch")
    ).when(
        F.abs((F.col("product_total_price") * (1 - F.col("product_discount_percentage") / 100) - F.col("product_discounted_total"))) >= 0.05,
        F.lit("ERROR: Discounted Total Mismatch")
    ).otherwise(F.lit("ALL_VALID"))
)

# Filter ALL_VALID Only
df_silver = df_silver.filter(F.col("calculation_audit_status") == "ALL_VALID")

# إضافة الخصومات والعملة قبل ترحيل السيلفر
df_silver = df_silver.withColumn("currency", lit("USD"))
df_silver = df_silver.withColumn(
    "product_discount_amount",
    F.round(F.col('product_total_price') - F.col('product_discounted_total'), 2)
)

# الختم الزمني لمرحلة السيلفر
df_silver = df_silver.withColumn("silver_loaded_at", current_timestamp())

load_layer_to_bigquery(
    client=client,
    project_id=project_id,
    layer="silver",
    table_name="orders",
    df=df_silver,
    dedup_col="order_id",
)

# ==========================================
# 4. Gold Layer
# ==========================================
# إضافة ختم الجولد والتاريخ على البيانات المنظفة
df_gold = df_silver.withColumn("gold_loaded_at", current_timestamp())

fact_orders = df_gold.select(
    'cart_id',
    'order_id',
    F.col('userId').alias('user_id'),
    'product_id',
    'product_quantity',
    'product_price',
    'product_total_price',
    'product_discounted_total',
    'product_discount_amount',
    'bronze_loaded_at',
    'silver_loaded_at',
    'gold_loaded_at'
)

load_layer_to_bigquery(
    client=client,
    project_id=project_id,
    layer="gold",
    table_name="orders",
    df=fact_orders,
    dedup_col="order_id",
)
