from dotenv import load_dotenv
import os
import psycopg2

load_dotenv()

conn = psycopg2.connect(os.getenv("NEON_DB_URL"))
cur = conn.cursor()

cur.execute("""
    SELECT content, embedding
    FROM judgment_chunks
    WHERE embedding IS NOT NULL
    LIMIT 1;
""")

row = cur.fetchone()

print("Content:", row[0][:200])
print("Embedding:", str(row[1])[:100])


print("pgvector:", cur.fetchall())
conn.close()