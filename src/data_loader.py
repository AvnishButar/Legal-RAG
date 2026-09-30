from sqlalchemy import text

from database import engine


    
def get_all_judgment_chunks():
    query = text("""
        SELECT
            id,
            judgment_id,
            chunk_index,
            content,
            section_type,
            word_count,
            token_count,
            embedding
        FROM judgment_chunks
        WHERE content IS NOT NULL
          AND TRIM(content) <> ''
        ORDER BY judgment_id, chunk_index
    """)

    with engine.connect() as connection:
        rows = connection.execute(query).mappings().all()

    return [dict(row) for row in rows]

def get_legal_corpus():
    query = text("""
        SELECT
            id,
            source_document,
            section_number,
            title,
            content,
            chapter,
            punishment,
            classification,
            embedding
        FROM legal_corpus
        WHERE content IS NOT NULL
          AND TRIM(content) <> ''
        ORDER BY id
    """)

    with engine.connect() as connection:
        rows = connection.execute(query).mappings().all()

    return [dict(row) for row in rows]