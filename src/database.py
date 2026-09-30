import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

NEON_DB_URL = os.getenv("NEON_DB_URL")

if not NEON_DB_URL:
    raise ValueError("NEON_DB_URL is not set")

# Use Psycopg 3 instead of psycopg2
if NEON_DB_URL.startswith("postgresql://"):
    NEON_DB_URL = NEON_DB_URL.replace(
        "postgresql://",
        "postgresql+psycopg://",
        1
    )

engine = create_engine(
    NEON_DB_URL,
    pool_pre_ping=True
)


def test_connection():
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT version();")
        )
        return result.fetchone()[0]


if __name__ == "__main__":
    print("Connected to Neon:")
    print(test_connection())