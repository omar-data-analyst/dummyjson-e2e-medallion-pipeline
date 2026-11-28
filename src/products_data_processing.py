# -*- coding: utf-8 -*-
import json
import sys
from pathlib import Path
import requests
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.functions import col, concat_ws, current_timestamp
from pyspark.sql.types import StringType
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
    .appName("RestaurantProductsAPItoSpark") \
    .getOrCreate()

url = 'https://dummyjson.com/products?limit=200'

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
    products_list = json_data.get("products", [])

    json_strings = [json.dumps(item) for item in products_list]
    rdd = spark.sparkContext.parallelize(json_strings)
    raw_df = spark.read.json(rdd)
except Exception as e:
    raise RuntimeError(f"Failed to fetch products data from API after retries: {e}")
finally:
    http.close()

raw_df.printSchema()
raw_df.show(5)

project_id = "dummyjson-e2e-pipeline"
client = bigquery.Client(project=project_id)

# ==========================================
# 2. Bronze Layer
# ==========================================
df_bronze = raw_df.select(
    col("id"),
    col("title"),
    col("description"),
    col("category"),
    col("price"),
    col("discountPercentage"),
    col("rating"),
    col("stock"),
    col("brand"),
    col("sku"),
    col("weight"),
    concat_ws(',', col('tags')).alias('all_tags'),
    col("meta.createdAt").alias("created_at"),
    col("meta.updatedAt").alias("updated_at"),
    col("meta.barcode").alias("barcode"),
    col("dimensions.width").alias("dimension_width"),
    col("dimensions.height").alias("dimension_height"),
    col("dimensions.depth").alias("dimension_depth"),
    col("warrantyInformation"),
    col("shippingInformation"),
    col("availabilityStatus"),
    col("returnPolicy"),
    col("minimumOrderQuantity")
)

# إضافة ختم البرونز والمفتاح البديل اليومي الثابت (YYYY-MM-DD)
df_bronze = df_bronze.withColumn("bronze_loaded_at", current_timestamp())
df_bronze = df_bronze.withColumn(
    'product_id',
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
    table_name="products",
    df=df_bronze,
    dedup_col="product_id",
)

# ==========================================
# 3. Cleaning Stage & Silver Layer
# ==========================================
# الفلترة الآمنة بدون مقارنة النص الفارغ مع الحقول الرقمية
df_silver = df_bronze.filter(
    (col('id').isNotNull()) &
    (col('id') > 0) &
    (col('sku').isNotNull()) &
    (col('sku') != '')
)

string_column_names = [field.name for field in df_silver.schema.fields if isinstance(field.dataType, StringType)]
for column_name in string_column_names:
    df_silver = df_silver.withColumn(column_name, F.regexp_replace(F.col(column_name), r"\s+", " "))

df_silver = df_silver.withColumn(
    'brand',
    F.when(F.col('brand').isNull(), 'Unknown').otherwise(F.col('brand'))
)

brand_mapping = {
    "Guchi": "Gucci", "Guzzi": "Gucci", "Chanell": "Chanel",
    "Esence": "Essence", "Diorr": "Dior", "Calvin": "Calvin Klein"
}
df_silver = df_silver.replace(brand_mapping, subset=["brand"])

info_and_desc_columns = ['description', 'warrantyInformation', 'shippingInformation']
for column_name in info_and_desc_columns:
    df_silver = df_silver.withColumn(
        column_name,
        F.when(F.col(column_name).isNull(), 'Unknown').otherwise(F.col(column_name))
    )

df_silver = df_silver.withColumn(
    'price',
    F.when(F.col('price') < 0, F.abs(F.col('price'))).otherwise(F.col('price'))
)

df_silver = df_silver.withColumn('created_at', F.to_date(F.to_timestamp(F.col('created_at'), "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'")))
df_silver = df_silver.withColumn('updated_at', F.to_date(F.to_timestamp(F.col('updated_at'), "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'")))

df_silver = df_silver.withColumn("silver_loaded_at", current_timestamp())

load_layer_to_bigquery(
    client=client,
    project_id=project_id,
    layer="silver",
    table_name="products",
    df=df_silver,
    dedup_col="product_id",
)

# ==========================================
# 4. Gold Layer
# ==========================================
df_gold = df_silver.withColumn('final_price', F.round(F.col('price') - (F.col('price') * (F.col('discountPercentage') / 100)), 2))
df_gold = df_gold.withColumn('inventory_value', F.round(F.col('stock') * F.col('price'), 2))
df_gold = df_gold.withColumn('product_volume', F.round(F.col('dimension_width') * F.col('dimension_height') * F.col('dimension_depth'), 2))
df_gold = df_gold.withColumn('gold_loaded_at', current_timestamp())

dim_products = df_gold.select([
    'product_id', 'id', 'sku', 'price', 'discountPercentage', 'final_price',
    'stock', 'inventory_value', 'rating', 'weight', 'product_volume',
    'minimumOrderQuantity', 'gold_loaded_at', 'silver_loaded_at', 'bronze_loaded_at'
])

dim_products_profile = df_gold.select([
    'product_id', 'id', 'title', 'category', 'brand', 'all_tags',
    'created_at', 'description', 'gold_loaded_at', 'silver_loaded_at', 'bronze_loaded_at'
]).distinct()

dim_prods_logistics_policies = df_gold.select([
    'product_id', 'id', 'barcode', 'availabilityStatus', 'shippingInformation',
    'warrantyInformation', 'returnPolicy', 'dimension_width', 'dimension_depth',
    'dimension_height', 'gold_loaded_at', 'silver_loaded_at', 'bronze_loaded_at'
]).distinct()

gold_tables = {
    'dim_products': dim_products,
    'dim_products_profile': dim_products_profile,
    'dim_products_logistics_policies': dim_prods_logistics_policies,
}

for table_name, df_table in gold_tables.items():
    load_layer_to_bigquery(
        client=client,
        project_id=project_id,
        layer="gold",
        table_name=table_name,
        df=df_table,
        dedup_col="product_id",
    )
