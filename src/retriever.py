
from sentence_transformers import SentenceTransformer

from rank_bm25 import BM25Okapi
from data_loader import (
    get_judgment_chunks,
    get_legal_corpus,
    get_all_judgment_chunks
)
def some_ner_based_function():
    from ner import (
        extract_entities,
        create_legal_keys,
        match_legal_keys
    )
# data loading
def load_retrieval_data(judgment_id):
    judgment_chunks = get_judgment_chunks(judgment_id)
    legal_corpus = get_legal_corpus()

    return judgment_chunks, legal_corpus

def load_all_retrieval_data():

    judgment_chunks = get_all_judgment_chunks()

    legal_corpus = get_legal_corpus()

    return judgment_chunks, legal_corpus

# bm25 retrieval

def bm25_retrieve(query, judgment_chunks, top_k=10):
    documents = [
        chunk["content"]
        for chunk in judgment_chunks
    ]

    tokenized_documents = [
        document.lower().split()
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(tokenized_query)

    ranked_chunks = sorted(
        zip(judgment_chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        {
            **chunk,
            "bm25_score": float(score)
        }
        for chunk, score in ranked_chunks[:top_k]
    ]

def bm25_retrieve_legal_corpus(query, legal_corpus, top_k=10):
    documents = [
        f"{row['title']} {row['content']}"
        for row in legal_corpus
    ]

    tokenized_documents = [
        document.lower().split()
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(tokenized_query)

    ranked_rows = sorted(
        zip(legal_corpus, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        {
            **row,
            "bm25_score": float(score)
        }
        for row, score in ranked_rows[:top_k]
    ]

def normalize_bm25_scores(results):
    if not results:
        return results

    scores = [
        result["bm25_score"]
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
                (result["bm25_score"] - min_score)
                / (max_score - min_score)
            )

    return results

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

def combined_bm25_retrieve(
    query,
    judgment_chunks,
    legal_corpus,
    top_k=8
):
    judgment_results = bm25_retrieve(
        query,
        judgment_chunks,
        top_k=len(judgment_chunks)
    )

    legal_results = bm25_retrieve_legal_corpus(
        query,
        legal_corpus,
        top_k=len(legal_corpus)
    )

    judgment_results = normalize_bm25_scores(
        judgment_results
    )

    legal_results = normalize_bm25_scores(
        legal_results
    )

    combined_results = []

    for result in judgment_results:
        combined_results.append({
            "source": "judgment",
            "score": result["normalized_score"],
            "content": result["content"],
            "chunk_index": result.get("chunk_index"),
            "data": result
        })

    for result in legal_results:
        combined_results.append({
            "source": "legal_corpus",
            "score": result["normalized_score"],
            "content": result["content"],
            "data": result
        })

    combined_results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return combined_results[:top_k]


def retrieve_for_summary(
    judgment_id=None,
    query=SUMMARY_QUERY,
    top_k=8,
    judgment_chunks=None,
    legal_corpus=None
):
    # Support positional argument being query string if judgment_chunks passed
    if isinstance(judgment_id, str) and judgment_chunks is not None:
        query = judgment_id
        judgment_id = None

    if judgment_chunks is None or legal_corpus is None:
        if judgment_id is None:
            raise ValueError("Either judgment_id or (judgment_chunks and legal_corpus) must be provided.")
        judgment_chunks, legal_corpus = load_retrieval_data(judgment_id)

    if not judgment_chunks:
        return []

    return combined_bm25_retrieve(
        query=query,
        judgment_chunks=judgment_chunks,
        legal_corpus=legal_corpus,
        top_k=top_k
    )




