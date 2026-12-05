import os
import sys
from google.cloud import bigquery


def run_comments_quality_checks(
    snapshot_date: str,
    project_id: str,
    gold_dataset: str = "gold",
) -> None:
    """
    ينفّذ فحوصات جودة البيانات لكيان التعليقات (comments) في BigQuery
    ليوم تشغيل محدد (snapshot_date بصيغة YYYY-MM-DD).
    """
    client = bigquery.Client(project=project_id)

    dim_comments_fqn = f"`{project_id}.{gold_dataset}.dim_comments`"
    dim_users_fqn = f"`{project_id}.{gold_dataset}.dim_comments_users`"

    print(f"--- Starting Comments Data Quality Checks for: {snapshot_date} ---")

    # تجهيز معامل التاريخ لتمريره بأمان إلى استعلامات BigQuery (يمنع SQL Injection)
    query_params = [
        bigquery.ScalarQueryParameter("snapshot_date", "DATE", snapshot_date)
    ]
    job_config = bigquery.QueryJobConfig(query_parameters=query_params)

    # 1. فحص القيم الفارغة في المفاتيح الأساسية وقيم engagement_tier و likes
    checks_sql = f"""
        SELECT
            COUNT(*) AS current_rows,
            COUNTIF(comment_id IS NULL OR TRIM(comment_id) = '') AS null_comment_ids,
            COUNTIF(postId IS NULL OR postId <= 0) AS invalid_post_ids,
            COUNTIF(likes IS NULL OR likes < 0) AS invalid_likes,
            COUNTIF(
                engagement_tier IS NULL
                OR engagement_tier NOT IN ('High Engagement', 'Moderate', 'Low')
            ) AS invalid_engagement_tiers
        FROM {dim_comments_fqn}
        WHERE DATE(bronze_loaded_at) = @snapshot_date
    """

    row = list(client.query(checks_sql, job_config=job_config).result())[0]

    # إيقاف التشغيل إذا وُجدت مفاتيح مفقودة أو قيم غير منطقية
    if (
        row.null_comment_ids > 0
        or row.invalid_post_ids > 0
        or row.invalid_likes > 0
        or row.invalid_engagement_tiers > 0
    ):
        raise ValueError(
            f"❌ COMMENTS QUALITY FAILED on {snapshot_date}: "
            f"null_comment_ids={row.null_comment_ids}, "
            f"invalid_post_ids={row.invalid_post_ids}, "
            f"invalid_likes={row.invalid_likes}, "
            f"invalid_engagement_tiers={row.invalid_engagement_tiers}"
        )

    # 2. فحص ترابط المستخدمين في dim_comments_users لليوم نفسه
    users_check_sql = f"""
        SELECT
            COUNT(*) AS user_rows,
            COUNTIF(user_id IS NULL OR user_id <= 0) AS invalid_user_ids,
            COUNTIF(comment_id IS NULL OR TRIM(comment_id) = '') AS missing_comment_links
        FROM {dim_users_fqn}
        WHERE DATE(bronze_loaded_at) = @snapshot_date
    """

    user_row = list(client.query(users_check_sql, job_config=job_config).result())[0]

    if user_row.invalid_user_ids > 0 or user_row.missing_comment_links > 0:
        raise ValueError(
            f"❌ COMMENTS USERS QUALITY FAILED on {snapshot_date}: "
            f"invalid_user_ids={user_row.invalid_user_ids}, "
            f"missing_comment_links={user_row.missing_comment_links}"
        )

    # 3. مقارنة عدد صفوف اليوم بمتوسط آخر 7 أيام (قبل تاريخ الفحص)
    history_sql = f"""
        WITH daily_counts AS (
            SELECT
                DATE(bronze_loaded_at) AS dt,
                COUNT(*) AS cnt
            FROM {dim_comments_fqn}
            WHERE DATE(bronze_loaded_at) < @snapshot_date
              AND DATE(bronze_loaded_at) >= DATE_SUB(@snapshot_date, INTERVAL 7 DAY)
            GROUP BY dt
        )
        SELECT AVG(cnt) AS avg_7d_count
        FROM daily_counts
    """

    hist_row = list(client.query(history_sql, job_config=job_config).result())[0]
    avg_7d = hist_row.avg_7d_count

    if avg_7d is not None and avg_7d > 0:
        if row.current_rows < (avg_7d * 0.5):
            raise ValueError(
                f"❌ VOLUME DROP on {snapshot_date}: "
                f"current_rows ({row.current_rows}) < 50% of 7d avg ({avg_7d:.1f})"
            )

    avg_display = f"{avg_7d:.1f}" if avg_7d is not None else "N/A"
    print(
        f"✅ Comments Quality PASSED for {snapshot_date} | "
        f"dim_comments_rows={row.current_rows}, "
        f"dim_users_rows={user_row.user_rows}, "
        f"7d_avg={avg_display}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise ValueError("Usage: python comments_quality_checks.py YYYY-MM-DD")

    snapshot_dt = sys.argv[1]
    bq_project = os.environ.get("GCP_PROJECT_ID") or os.environ.get("BIGQUERY_PROJECT")
    bq_gold_dataset = os.environ.get("BQ_GOLD_DATASET", "gold")

    if not bq_project:
        raise ValueError("Missing GCP_PROJECT_ID or BIGQUERY_PROJECT environment variable.")

    run_comments_quality_checks(
        snapshot_date=snapshot_dt,
        project_id=bq_project,
        gold_dataset=bq_gold_dataset,
    )
