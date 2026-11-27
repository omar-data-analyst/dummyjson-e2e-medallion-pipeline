# -*- coding: utf-8 -*-
import pandas as pd
from google.cloud import bigquery
from pyspark.sql import DataFrame as SparkDataFrame


def load_layer_to_bigquery(
    client: bigquery.Client,
    project_id: str,
    layer: str,
    table_name: str,
    df,
    dedup_col: str,
):
    table_id = f"{project_id}.{layer}.{table_name}"

    if isinstance(df, SparkDataFrame):
        new_df = df.toPandas()
    else:
        new_df = df.copy()

    try:
        query = f"SELECT * FROM `{table_id}`"
        old_df = client.query(query).to_dataframe()
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=[dedup_col], keep="last")
        print(f"Merged existing data for {table_id}.")
    except Exception as e:
        print(f"Table {table_id} not found or first run. Uploading new data only. Details: {e}")
        combined_df = new_df

    if dedup_col in combined_df.columns:
        combined_df[dedup_col] = combined_df[dedup_col].astype(str)

    job_config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    job = client.load_table_from_dataframe(combined_df, table_id, job_config=job_config)
    job.result()
    print(f"Uploaded {len(combined_df)} rows to {table_id}.")
