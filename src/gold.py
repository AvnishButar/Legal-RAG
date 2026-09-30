import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("NEON_DB_URL")

if not DATABASE_URL:
    raise ValueError("NEON_DB_URL not found")


engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)


query = text("""
    SELECT
        column_name,
        data_type
    FROM information_schema.columns
    WHERE table_name = 'gold_summaries'
    ORDER BY ordinal_position
""")


with engine.connect() as connection:

    rows = connection.execute(query).mappings().all()

    print("\nGOLD_SUMMARIES COLUMNS")
    print("=" * 50)

    for row in rows:
        print(
            f"{row['column_name']} -> "
            f"{row['data_type']}"
        )