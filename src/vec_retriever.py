from sentence_transformers import SentenceTransformer
import numpy as np

from data_loader import get_judgment_chunks, get_legal_corpus


# --------------------------------------------------
# Embedding model
# --------------------------------------------------

MODEL_NAME = "BAAI/bge-base-en-v1.5"

embedding_model = SentenceTransformer(MODEL_NAME)


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_retrieval_data(judgment_id):
    judgment_chunks = get_judgment_chunks(judgment_id)
    legal_corpus = get_legal_corpus()

    return judgment_chunks, legal_corpus


# --------------------------------------------------
# Cosine similarity
# --------------------------------------------------

def cosine_similarity(query_embedding, document_embeddings):

    query_embedding = np.asarray(query_embedding)
    document_embeddings = np.asarray(document_embeddings)

    # Normalize
    query_embedding = query_embedding / (
        np.linalg.norm(query_embedding) + 1e-10
    )

    document_embeddings = document_embeddings / (
        np.linalg.norm(
            document_embeddings,
            axis=1,
            keepdims=True
        ) + 1e-10
    )

    scores = np.dot(
        document_embeddings,
        query_embedding
    )

    return scores


# --------------------------------------------------
# Vector retrieval from judgment chunks
# --------------------------------------------------

def vector_retrieve(
    query,
    judgment_chunks,
    top_k=10
):

    documents = [
        chunk["content"]
        for chunk in judgment_chunks
    ]

    if not documents:
        return []

    # Query embedding
    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True
    )

    # Document embeddings
    document_embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # Similarity scores
    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )

    ranked_chunks = sorted(
        zip(judgment_chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        {
            **chunk,
            "vector_score": float(score)
        }
        for chunk, score in ranked_chunks[:top_k]
    ]


# --------------------------------------------------
# Vector retrieval from legal corpus
# --------------------------------------------------

def vector_retrieve_legal_corpus(
    query,
    legal_corpus,
    top_k=10
):

    documents = [
        f"{row['title']} {row['content']}"
        for row in legal_corpus
    ]

    if not documents:
        return []

    # Query embedding
    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True
    )

    # Document embeddings
    document_embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # Similarity scores
    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )

    ranked_rows = sorted(
        zip(legal_corpus, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        {
            **row,
            "vector_score": float(score)
        }
        for row, score in ranked_rows[:top_k]
    ]


# --------------------------------------------------
# Normalize vector scores
# --------------------------------------------------

def normalize_vector_scores(results):

    if not results:
        return results

    scores = [
        result["vector_score"]
        for result in results
    ]

    min_score = min(scores)
    max_score = max(scores)

    if max_score == min_score:

        for result in results:
            result["normalized_score"] = 1.0

    else:

        for result in results:
            result["normalized_score"] = (
                (result["vector_score"] - min_score)
                / (max_score - min_score)
            )

    return results


# --------------------------------------------------
# Summary query
# --------------------------------------------------

SUMMARY_QUERY = """
case background facts
main legal issue
arguments of parties
court's reasoning
legal provisions
precedents
court findings
final decision
judgment holding
"""


# --------------------------------------------------
# Combined vector retrieval
# --------------------------------------------------

def combined_vector_retrieve(
    query,
    judgment_chunks,
    legal_corpus,
    top_k=8
):

    # Retrieve from judgment
    judgment_results = vector_retrieve(
        query,
        judgment_chunks,
        top_k=len(judgment_chunks)
    )

    # Retrieve from legal corpus
    legal_results = vector_retrieve_legal_corpus(
        query,
        legal_corpus,
        top_k=len(legal_corpus)
    )

    # Normalize scores
    judgment_results = normalize_vector_scores(
        judgment_results
    )

    legal_results = normalize_vector_scores(
        legal_results
    )

    combined_results = []

    # Judgment results
    for result in judgment_results:

        combined_results.append({

            "source": "judgment",

            "score": result["normalized_score"],

            "content": result["content"],

            "chunk_index": result.get("chunk_index"),

            "data": result
        })

    # Legal corpus results
    for result in legal_results:

        combined_results.append({

            "source": "legal_corpus",

            "score": result["normalized_score"],

            "content": result["content"],

            "data": result
        })

    # Sort by similarity
    combined_results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return combined_results[:top_k]


# --------------------------------------------------
# Retrieval for summary
# --------------------------------------------------

def retrieve_for_summary(
    judgment_id=None,
    query=SUMMARY_QUERY,
    top_k=8,
    judgment_chunks=None,
    legal_corpus=None
):

    # Support positional query
    if (
        isinstance(judgment_id, str)
        and judgment_chunks is not None
    ):

        query = judgment_id
        judgment_id = None

    # Load data if not already provided
    if (
        judgment_chunks is None
        or legal_corpus is None
    ):

        if judgment_id is None:

            raise ValueError(
                "Either judgment_id or "
                "(judgment_chunks and legal_corpus) "
                "must be provided."
            )

        judgment_chunks, legal_corpus = (
            load_retrieval_data(judgment_id)
        )

    if not judgment_chunks:
        return []

    return combined_vector_retrieve(
        query=query,
        judgment_chunks=judgment_chunks,
        legal_corpus=legal_corpus,
        top_k=top_k
    )