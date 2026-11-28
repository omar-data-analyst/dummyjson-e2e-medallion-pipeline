# -*- coding: utf-8 -*-
import json
import sys
from pathlib import Path
import requests
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.functions import current_timestamp
from google.cloud import bigquery
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# إضافة جذر المشروع (dummyjson-e2e-medallion-pipeline) لاستيراد bq_loader.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bq_loader import load_layer_to_bigquery

# ===========================================
# 1. Export Data From Api (Open-Meteo Weather)
# ==========================================
spark = SparkSession.builder \
    .appName("WeatherAPItoSpark") \
    .getOrCreate()

url = 'https://api.open-meteo.com/v1/forecast'
params = {
    "latitude": 30.0444,
    "longitude": 31.2357,
    "current_weather": True
}

# Make retry_strategy for Requests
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

# Import Data from Api
try:
    response = http.get(url, params=params, timeout=20)
    response.raise_for_status()

    json_data = response.json()
    current_weather_data = json_data.get("current_weather", {})
    weather_list = [current_weather_data] if current_weather_data else []

    json_strings = [json.dumps(item) for item in weather_list]
    rdd = spark.sparkContext.parallelize(json_strings)
    raw_df = spark.read.json(rdd)

except Exception as e:
    raise RuntimeError(f"Failed to fetch weather data from API after retries: {e}")

finally:
    http.close()

# 3. Show Results
raw_df.printSchema()
raw_df.show()

project_id = "dummyjson-e2e-pipeline"
client = bigquery.Client(project=project_id)

# ==========================================
# 2. Bronze Layer
# ==========================================
df_bronze = raw_df.select(
    F.col("time"),
    F.col("temperature"),
    F.col("windspeed"),
    F.col("winddirection"),
    F.col("weathercode"),
    F.col("is_day"),
    F.col("interval")
)

# إضافة ختم البرونز والمفتاح البديل المعتمد على التاريخ اليومي الثابت (YYYY-MM-DD)
df_bronze = df_bronze.withColumn("bronze_loaded_at", current_timestamp())
df_bronze = df_bronze.withColumn(
    'weather_surrogate_id',
    F.concat(
        F.regexp_replace(F.col("time"), r"[^0-9]", ""),
        F.lit("_"),
        F.date_format(F.col("bronze_loaded_at"), "yyyy-MM-dd")
    )
)

load_layer_to_bigquery(
    client=client,
    project_id=project_id,
    layer="bronze",
    table_name="weather",
    df=df_bronze,
    dedup_col="weather_surrogate_id",
)

# ==========================================
# 3. Cleaning Stage & Silver Layer
# ==========================================
def clean_weather_data(df):
    # 1. Drop duplicates and nulls based on time
    df_clean = df.dropDuplicates(["time"])
    df_clean = df_clean.na.drop(subset=["time", "temperature"])

    # 2. Convert time string to proper Timestamp format
    df_clean = df_clean.withColumn(
        "weather_timestamp",
        F.to_timestamp(F.col("time"), "yyyy-MM-dd'T'HH:mm")
    )

    # 3. Clean numeric columns (Fix negative windspeed if any)
    df_clean = df_clean.withColumn(
        "windspeed",
        F.when(F.col("windspeed") < 0, 0.0).otherwise(F.col("windspeed"))
    )

    # 4. Add analytical category columns for Dashboard
    df_clean = df_clean.withColumn(
        "temp_category",
        F.when(F.col("temperature") >= 30, F.lit("Hot"))
         .when(F.col("temperature") >= 20, F.lit("Moderate"))
         .otherwise(F.lit("Cold"))
    )

    # Weather Code Description Mapping
    df_clean = df_clean.withColumn(
        "weather_condition",
        F.when(F.col("weathercode") == 0, F.lit("Clear Sky"))
         .when(F.col("weathercode").isin(1, 2, 3), F.lit("Cloudy"))
         .otherwise(F.lit("Other / Precipitation"))
    )

    # Wind Severity Mapping
    df_clean = df_clean.withColumn(
        "wind_severity",
        F.when(F.col("windspeed") < 10, F.lit("Calm"))
         .when(F.col("windspeed") <= 25, F.lit("Moderate Breeze"))
         .otherwise(F.lit("Strong Wind"))
    )

    # Day / Night Status Mapping
    df_clean = df_clean.withColumn(
        "day_night_status",
        F.when(F.col("is_day") == 1, F.lit("Daytime"))
         .otherwise(F.lit("Nighttime"))
    )

    return df_clean

# Apply Cleaning on df_bronze directly
df_silver = clean_weather_data(df_bronze)

# Add silver_loaded_at timestamp
df_silver = df_silver.withColumn("silver_loaded_at", current_timestamp())

load_layer_to_bigquery(
    client=client,
    project_id=project_id,
    layer="silver",
    table_name="weather",
    df=df_silver,
    dedup_col="weather_surrogate_id",
)

# ==========================================
# 4. Gold Layer (Star Schema Model)
# ==========================================
df_gold_base = df_silver.withColumn("gold_loaded_at", current_timestamp())

# dim_weather Table
dim_weather = df_gold_base.select([
    'weather_surrogate_id',
    'weather_timestamp',
    'temperature',
    'windspeed',
    'winddirection',
    'temp_category',
    'wind_severity',
    'gold_loaded_at',
    'silver_loaded_at',
    'bronze_loaded_at'
])

# Dimension Weather Conditions Table
dim_weather_conditions = df_gold_base.select([
    'weather_surrogate_id',
    'weathercode',
    'weather_condition',
    'day_night_status',
    'interval',
    'gold_loaded_at',
    'silver_loaded_at',
    'bronze_loaded_at'
]).distinct()

# Dimension Location Information Table (Fixed Coordinates for Cairo)
dim_weather_location = df_gold_base.select([
    'weather_surrogate_id',
    F.lit(30.0444).alias("latitude"),
    F.lit(31.2357).alias("longitude"),
    F.lit("Cairo").alias("city"),
    F.lit("Egypt").alias("country"),
    'gold_loaded_at',
    'silver_loaded_at',
    'bronze_loaded_at'
]).distinct()

gold_tables = {
    'dim_weather': dim_weather,
    'dim_weather_conditions': dim_weather_conditions,
    'dim_weather_location': dim_weather_location,
}

for table_name, df_table in gold_tables.items():
    load_layer_to_bigquery(
        client=client,
        project_id=project_id,
        layer="gold",
        table_name=table_name,
        df=df_table,
        dedup_col="weather_surrogate_id",
    )
