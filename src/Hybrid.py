from sentence_transformers import CrossEncoder

from retriever import (
    load_retrieval_data,
    bm25_retrieve,
    bm25_retrieve_legal_corpus,
    normalize_bm25_scores,
    SUMMARY_QUERY
)

from vec_retriever import (
    vector_retrieve,
    vector_retrieve_legal_corpus,
    normalize_vector_scores
)


# ============================================================
# CONFIGURATION
# ============================================================

# Weight given to BM25
BM25_WEIGHT = 0.6

# Weight given to vector similarity
VECTOR_WEIGHT = 0.4

# Number of candidates retrieved from each retriever
CANDIDATE_K = 50

# Number of candidates passed to reranker
RERANK_K = 20

# Final number of chunks sent to LLM
FINAL_K = 8


# ============================================================
# RERANKER
# ============================================================

RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

reranker = CrossEncoder(
    RERANKER_MODEL_NAME
)


# ============================================================
# RERANK FUNCTION
# ============================================================

def rerank_results(
    query,
    results,
    top_k=FINAL_K
):
    """
    Rerank hybrid retrieval candidates using
    a cross-encoder reranker.
    """

    if not results:
        return []

    # Create query-document pairs
    pairs = [
        [query, result["content"]]
        for result in results
    ]

    # Calculate reranker scores
    scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    # Store reranker score
    for result, score in zip(results, scores):

        result["rerank_score"] = float(score)

    # Sort by reranker score
    results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    # Return final top K
    return results[:top_k]


# ============================================================
# HYBRID RETRIEVAL
# ============================================================

def hybrid_retrieve(
    query,
    judgment_chunks,
    legal_corpus,
    top_k=FINAL_K,
    candidate_k=CANDIDATE_K,
    rerank_k=RERANK_K,
    bm25_weight=BM25_WEIGHT,
    vector_weight=VECTOR_WEIGHT
):
    """
    Hybrid retrieval pipeline:

        BM25
          +
        Vector Retrieval
          ↓
        Score Fusion
          ↓
        Candidate Selection
          ↓
        Cross Encoder Reranking
          ↓
        Final Top-K
    """

    # ========================================================
    # 1. BM25 RETRIEVAL
    # ========================================================

    bm25_judgments = bm25_retrieve(
        query=query,
        judgment_chunks=judgment_chunks,
        top_k=min(
            candidate_k,
            len(judgment_chunks)
        )
    )

    bm25_legal = bm25_retrieve_legal_corpus(
        query=query,
        legal_corpus=legal_corpus,
        top_k=min(
            candidate_k,
            len(legal_corpus)
        )
    )


    # ========================================================
    # 2. NORMALIZE BM25 SCORES
    # ========================================================

    bm25_judgments = normalize_bm25_scores(
        bm25_judgments
    )

    bm25_legal = normalize_bm25_scores(
        bm25_legal
    )


    # ========================================================
    # 3. VECTOR RETRIEVAL
    # ========================================================

    vector_judgments = vector_retrieve(
        query=query,
        judgment_chunks=judgment_chunks,
        top_k=min(
            candidate_k,
            len(judgment_chunks)
        )
    )

    vector_legal = vector_retrieve_legal_corpus(
        query=query,
        legal_corpus=legal_corpus,
        top_k=min(
            candidate_k,
            len(legal_corpus)
        )
    )


    # ========================================================
    # 4. NORMALIZE VECTOR SCORES
    # ========================================================

    vector_judgments = normalize_vector_scores(
        vector_judgments
    )

    vector_legal = normalize_vector_scores(
        vector_legal
    )


    # ========================================================
    # 5. CREATE LOOKUP MAPS
    # ========================================================

    # --------------------------------------------------------
    # Judgment chunks
    # --------------------------------------------------------

    bm25_judgment_map = {
        result.get("chunk_index"): result
        for result in bm25_judgments
        if result.get("chunk_index") is not None
    }

    vector_judgment_map = {
        result.get("chunk_index"): result
        for result in vector_judgments
        if result.get("chunk_index") is not None
    }


    # --------------------------------------------------------
    # Legal corpus
    # --------------------------------------------------------

    # Try to identify a unique ID field.
    #
    # Change this if your legal corpus uses a different
    # unique column.

    def get_legal_id(row):

        for key in [
            "id",
            "legal_id",
            "document_id",
            "chunk_id"
        ]:

            if key in row:
                return row[key]

        return None


    bm25_legal_map = {
        get_legal_id(result): result
        for result in bm25_legal
        if get_legal_id(result) is not None
    }

    vector_legal_map = {
        get_legal_id(result): result
        for result in vector_legal
        if get_legal_id(result) is not None
    }


    # ========================================================
    # 6. COMBINE JUDGMENT RESULTS
    # ========================================================

    combined_results = []

    for chunk in judgment_chunks:

        chunk_id = chunk.get("chunk_index")

        bm25_result = bm25_judgment_map.get(
            chunk_id
        )

        vector_result = vector_judgment_map.get(
            chunk_id
        )

        # ----------------------------------------------------
        # BM25 score
        # ----------------------------------------------------

        if bm25_result:

            bm25_score = bm25_result.get(
                "normalized_score",
                0.0
            )

        else:

            bm25_score = 0.0


        # ----------------------------------------------------
        # Vector score
        # ----------------------------------------------------

        if vector_result:

            vector_score = vector_result.get(
                "normalized_score",
                0.0
            )

        else:

            vector_score = 0.0


        # ----------------------------------------------------
        # Hybrid score
        # ----------------------------------------------------

        hybrid_score = (
            bm25_weight * bm25_score
            +
            vector_weight * vector_score
        )


        combined_results.append({

            "source": "judgment",

            "content": chunk["content"],

            "chunk_index": chunk_id,

            "score": float(hybrid_score),

            "bm25_score": float(bm25_score),

            "vector_score": float(vector_score),

            "data": chunk

        })


    # ========================================================
    # 7. COMBINE LEGAL CORPUS RESULTS
    # ========================================================

    for row in legal_corpus:

        row_id = get_legal_id(row)

        bm25_result = bm25_legal_map.get(
            row_id
        )

        vector_result = vector_legal_map.get(
            row_id
        )


        # ----------------------------------------------------
        # BM25 score
        # ----------------------------------------------------

        if bm25_result:

            bm25_score = bm25_result.get(
                "normalized_score",
                0.0
            )

        else:

            bm25_score = 0.0


        # ----------------------------------------------------
        # Vector score
        # ----------------------------------------------------

        if vector_result:

            vector_score = vector_result.get(
                "normalized_score",
                0.0
            )

        else:

            vector_score = 0.0


        # ----------------------------------------------------
        # Hybrid score
        # ----------------------------------------------------

        hybrid_score = (
            bm25_weight * bm25_score
            +
            vector_weight * vector_score
        )


        combined_results.append({

            "source": "legal_corpus",

            "content": row["content"],

            "score": float(hybrid_score),

            "bm25_score": float(bm25_score),

            "vector_score": float(vector_score),

            "data": row

        })


    # ========================================================
    # 8. SORT BY HYBRID SCORE
    # ========================================================

    combined_results.sort(
        key=lambda x: x["score"],
        reverse=True
    )


    # ========================================================
    # 9. SELECT RERANK CANDIDATES
    # ========================================================

    rerank_candidates = combined_results[
        :rerank_k
    ]


    # ========================================================
    # 10. CROSS-ENCODER RERANKING
    # ========================================================

    final_results = rerank_results(
        query=query,
        results=rerank_candidates,
        top_k=top_k
    )


    # ========================================================
    # 11. RETURN FINAL RESULTS
    # ========================================================

    return final_results


# ============================================================
# RETRIEVE FOR SUMMARY
# ============================================================

def retrieve_for_summary(
    judgment_id=None,
    query=SUMMARY_QUERY,
    top_k=FINAL_K,
    judgment_chunks=None,
    legal_corpus=None,
    bm25_weight=BM25_WEIGHT,
    vector_weight=VECTOR_WEIGHT
):
    """
    Main function used by the evaluation pipeline.

    Compatible with the old retriever.py interface.
    """

    # --------------------------------------------------------
    # Support positional query
    # --------------------------------------------------------

    if (
        isinstance(judgment_id, str)
        and judgment_chunks is not None
    ):

        query = judgment_id
        judgment_id = None


    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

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
            load_retrieval_data(
                judgment_id
            )
        )


    # --------------------------------------------------------
    # Empty check
    # --------------------------------------------------------

    if not judgment_chunks:

        return []


    # --------------------------------------------------------
    # Hybrid + Reranking
    # --------------------------------------------------------

    return hybrid_retrieve(

        query=query,

        judgment_chunks=judgment_chunks,

        legal_corpus=legal_corpus,

        top_k=top_k,

        candidate_k=CANDIDATE_K,

        rerank_k=RERANK_K,

        bm25_weight=bm25_weight,

        vector_weight=vector_weight
    )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print(
        "Hybrid retriever with reranking loaded successfully."
    )

    print(
        f"BM25 weight: {BM25_WEIGHT}"
    )

    print(
        f"Vector weight: {VECTOR_WEIGHT}"
    )

    print(
        f"Candidate K: {CANDIDATE_K}"
    )

    print(
        f"Rerank K: {RERANK_K}"
    )

    print(
        f"Final K: {FINAL_K}"
    )