from pathlib import Path
import csv
import re

from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from retriever import (
    combined_bm25_retrieve,
    load_all_retrieval_data
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_FILE = PROJECT_ROOT / "retrieval_evaluation_results.csv"

# Evaluate these Top-K values
TOP_K_VALUES = [1, 3, 5]


# ============================================================
# EMBEDDING MODEL
# ============================================================

print("\nLoading BGE embedding model...")

embedding_model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

print("BGE embedding model loaded.")


# ============================================================
# EVALUATION QUERIES
# ============================================================
#
# reference_text is the expected/relevant legal content.
#
# IMPORTANT:
# This is retrieval evaluation.
# We are NOT generating a summary.
#
# You can add more evaluation queries here.
#
# ============================================================

EVALUATION_QUERIES = [

    {
        "query": "Section 300 IPC",

        "reference_text": """
        Section 300 of the Indian Penal Code defines murder.
        Except in cases falling under the exceptions specified
        in the section, culpable homicide is murder if the act
        is done with the intention of causing death, or if it is
        done with the intention of causing such bodily injury
        as is likely to cause death, or if the offender knows
        that his act is imminently dangerous to life.
        """
    },

    {
        "query":
        "Kesavananda Bharati v. State of Kerala (1973)",

        "reference_text": """
        In Kesavananda Bharati v. State of Kerala, the Supreme
        Court ruled that although Parliament has the power to
        amend the Constitution under Article 368, it cannot alter
        or destroy the basic structure of the Constitution.

        The judgment established the Basic Structure Doctrine.
        The doctrine protects fundamental features of the
        Constitution from being destroyed through constitutional
        amendments.
        """
    }

]


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    text = str(text)

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# EXTRACT RETRIEVED TEXT
# ============================================================

def get_retrieved_text(retrieved_results):

    texts = []

    for result in retrieved_results:

        content = result.get(
            "content",
            ""
        )

        if content:

            texts.append(
                str(content)
            )

    return "\n".join(texts)


# ============================================================
# ROUGE
# ============================================================

def calculate_rouge(
    retrieved_text,
    reference_text
):

    scorer = rouge_scorer.RougeScorer(
        [
            "rouge1",
            "rouge2",
            "rougeL"
        ],
        use_stemmer=True
    )

    scores = scorer.score(
        reference_text,
        retrieved_text
    )

    return {

        "rouge1":
            scores["rouge1"].fmeasure,

        "rouge2":
            scores["rouge2"].fmeasure,

        "rougeL":
            scores["rougeL"].fmeasure

    }


# ============================================================
# COSINE SIMILARITY
# ============================================================

def calculate_cosine_similarity(
    retrieved_text,
    reference_text
):

    if not retrieved_text:
        return 0.0

    if not reference_text:
        return 0.0

    embeddings = embedding_model.encode(
        [
            reference_text,
            retrieved_text
        ],
        normalize_embeddings=True
    )

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return float(similarity)


# ============================================================
# LEGAL COVERAGE
# ============================================================
#
# Simple automatic proxy:
#
# We extract legal anchors such as:
#
# IPC 300
# Section 300
# Article 368
# Kesavananda Bharati
#
# and check how many appear in retrieved text.
#
# Score:
#
# matched anchors / total anchors
#
# ============================================================

def extract_legal_anchors(text):

    text = normalize_text(text)

    anchors = set()

    # Section 300 / section 300
    sections = re.findall(
        r"\bsection\s+(\d+[a-z]?)\b",
        text
    )

    for section in sections:

        anchors.add(
            f"section {section}"
        )

    # IPC 300 / ipc 300
    ipc_sections = re.findall(
        r"\bipc\s+(\d+[a-z]?)\b",
        text
    )

    for section in ipc_sections:

        anchors.add(
            f"ipc {section}"
        )

    # Article 368
    articles = re.findall(
        r"\barticle\s+(\d+[a-z]?)\b",
        text
    )

    for article in articles:

        anchors.add(
            f"article {article}"
        )

    # Important case names
    case_patterns = [
        "kesavananda bharati",
        "virsa singh",
        "minerva mills",
        "indira nehru gandhi"
    ]

    for case_name in case_patterns:

        if case_name in text:

            anchors.add(
                case_name
            )

    return anchors


def calculate_legal_coverage(
    retrieved_text,
    reference_text
):

    reference_anchors = extract_legal_anchors(
        reference_text
    )

    if not reference_anchors:

        return 0.0

    retrieved_text = normalize_text(
        retrieved_text
    )

    matched = 0

    for anchor in reference_anchors:

        if anchor in retrieved_text:

            matched += 1

    return matched / len(
        reference_anchors
    )


# ============================================================
# IRRELEVANT RETRIEVAL %
# ============================================================
#
# A retrieved chunk is considered relevant if it has
# reasonable semantic similarity to the reference.
#
# Threshold can be adjusted.
#
# ============================================================

IRRELEVANCE_THRESHOLD = 0.35


def calculate_irrelevant_percentage(
    retrieved_results,
    reference_text
):

    if not retrieved_results:

        return 100.0

    reference_embedding = embedding_model.encode(
        reference_text,
        normalize_embeddings=True
    )

    irrelevant = 0

    for result in retrieved_results:

        content = result.get(
            "content",
            ""
        )

        if not content:

            irrelevant += 1

            continue

        chunk_embedding = embedding_model.encode(
            content,
            normalize_embeddings=True
        )

        similarity = cosine_similarity(
            [reference_embedding],
            [chunk_embedding]
        )[0][0]

        if similarity < IRRELEVANCE_THRESHOLD:

            irrelevant += 1

    return (
        irrelevant /
        len(retrieved_results)
    ) * 100


# ============================================================
# REDUNDANCY %
# ============================================================

def calculate_redundancy(
    retrieved_results
):

    if len(retrieved_results) <= 1:

        return 0.0

    normalized_chunks = []

    for result in retrieved_results:

        content = normalize_text(
            result.get(
                "content",
                ""
            )
        )

        normalized_chunks.append(
            content
        )

    duplicate_pairs = 0

    total_pairs = 0

    for i in range(
        len(normalized_chunks)
    ):

        for j in range(
            i + 1,
            len(normalized_chunks)
        ):

            total_pairs += 1

            if (
                normalized_chunks[i]
                ==
                normalized_chunks[j]
            ):

                duplicate_pairs += 1

    if total_pairs == 0:

        return 0.0

    return (
        duplicate_pairs /
        total_pairs
    ) * 100


# ============================================================
# EVALUATE ONE QUERY
# ============================================================

def evaluate_query(
    query,
    reference_text,
    judgment_chunks,
    legal_corpus,
    top_k
):

    print("\n" + "=" * 70)

    print(
        f"QUERY: {query}"
    )

    print(
        f"TOP-K: {top_k}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # RETRIEVE FROM COMPLETE DATASET
    # --------------------------------------------------------

    retrieved_results = combined_bm25_retrieve(

        query=query,

        judgment_chunks=judgment_chunks,

        legal_corpus=legal_corpus,

        top_k=top_k
    )

    if not retrieved_results:

        print(
            "No results retrieved."
        )

        return None

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    for position, result in enumerate(
        retrieved_results,
        start=1
    ):

        print(
            f"\n{position}. "
            f"Source: {result.get('source')}"
        )

        print(
            f"BM25 Score: "
            f"{result.get('score', 0):.4f}"
        )

        content = result.get(
            "content",
            ""
        )

        print(
            f"Content: "
            f"{content[:300]}..."
        )

    # --------------------------------------------------------
    # COMBINE RETRIEVED TEXT
    # --------------------------------------------------------

    retrieved_text = get_retrieved_text(
        retrieved_results
    )

    # --------------------------------------------------------
    # ROUGE
    # --------------------------------------------------------

    rouge_scores = calculate_rouge(

        retrieved_text=

            retrieved_text,

        reference_text=

            reference_text
    )

    # --------------------------------------------------------
    # COSINE SIMILARITY
    # --------------------------------------------------------

    cosine_score = calculate_cosine_similarity(

        retrieved_text=

            retrieved_text,

        reference_text=

            reference_text
    )

    # --------------------------------------------------------
    # LEGAL COVERAGE
    # --------------------------------------------------------

    legal_coverage = calculate_legal_coverage(

        retrieved_text=

            retrieved_text,

        reference_text=

            reference_text
    )

    # --------------------------------------------------------
    # IRRELEVANT RETRIEVAL
    # --------------------------------------------------------

    irrelevant_percentage = (
        calculate_irrelevant_percentage(

            retrieved_results=

                retrieved_results,

            reference_text=

                reference_text
        )
    )

    # --------------------------------------------------------
    # REDUNDANCY
    # --------------------------------------------------------

    redundancy_percentage = (
        calculate_redundancy(

            retrieved_results=

                retrieved_results
        )
    )

    # --------------------------------------------------------
    # DISPLAY METRICS
    # --------------------------------------------------------

    print("\n" + "-" * 70)

    print("RETRIEVAL METRICS")

    print("-" * 70)

    print(
        f"ROUGE-1:              "
        f"{rouge_scores['rouge1']:.4f}"
    )

    print(
        f"ROUGE-2:              "
        f"{rouge_scores['rouge2']:.4f}"
    )

    print(
        f"ROUGE-L:              "
        f"{rouge_scores['rougeL']:.4f}"
    )

    print(
        f"Cosine Similarity:    "
        f"{cosine_score:.4f}"
    )

    print(
        f"Legal Coverage:       "
        f"{legal_coverage:.4f}"
    )

    print(
        f"Irrelevant Retrieval:  "
        f"{irrelevant_percentage:.2f}%"
    )

    print(
        f"Redundancy:            "
        f"{redundancy_percentage:.2f}%"
    )

    # --------------------------------------------------------
    # RETURN RESULT
    # --------------------------------------------------------

    return {

        "query":
            query,

        "top_k":
            top_k,

        "retrieved_count":
            len(retrieved_results),

        "rouge1":
            rouge_scores["rouge1"],

        "rouge2":
            rouge_scores["rouge2"],

        "rougeL":
            rouge_scores["rougeL"],

        "cosine_similarity":
            cosine_score,

        "legal_coverage":
            legal_coverage,

        "irrelevant_retrieval_percentage":
            irrelevant_percentage,

        "redundancy_percentage":
            redundancy_percentage
    }


# ============================================================
# SAVE RESULT
# ============================================================

def save_result(result):

    file_exists = RESULTS_FILE.exists()

    fieldnames = [

        "query",

        "top_k",

        "retrieved_count",

        "rouge1",

        "rouge2",

        "rougeL",

        "cosine_similarity",

        "legal_coverage",

        "irrelevant_retrieval_percentage",

        "redundancy_percentage"

    ]

    with open(

        RESULTS_FILE,

        "a",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fieldnames
        )

        if not file_exists:

            writer.writeheader()

        writer.writerow(result)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)

    print(
        "LEGAL RAG RETRIEVAL EVALUATION"
    )

    print("=" * 70)

    print(
        f"\nTotal evaluation queries: "
        f"{len(EVALUATION_QUERIES)}"
    )

    print(
        f"Top-K values: "
        f"{TOP_K_VALUES}"
    )

    print(
        f"Results file:\n"
        f"{RESULTS_FILE}"
    )

    # ========================================================
    # LOAD COMPLETE KNOWLEDGE BASE
    # ========================================================

    print(
        "\nLoading complete retrieval dataset..."
    )

    judgment_chunks, legal_corpus = (
        load_all_retrieval_data()
    )

    print(
        f"Total judgment chunks: "
        f"{len(judgment_chunks)}"
    )

    print(
        f"Total legal corpus entries: "
        f"{len(legal_corpus)}"
    )

    # ========================================================
    # RUN EVALUATION
    # ========================================================

    successful = 0

    failed = 0

    for evaluation in EVALUATION_QUERIES:

        query = evaluation["query"]

        reference_text = (
            evaluation["reference_text"]
        )

        for top_k in TOP_K_VALUES:

            try:

                result = evaluate_query(

                    query=query,

                    reference_text=
                        reference_text,

                    judgment_chunks=
                        judgment_chunks,

                    legal_corpus=
                        legal_corpus,

                    top_k=top_k
                )

                if result:

                    save_result(result)

                    successful += 1

                    print(
                        "\nResult saved successfully."
                    )

                else:

                    failed += 1

            except Exception as e:

                failed += 1

                print(
                    f"\nERROR for query "
                    f"'{query}' "
                    f"Top-{top_k}: {e}"
                )

                print(
                    "Continuing..."
                )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)

    print(
        "RETRIEVAL EVALUATION COMPLETE"
    )

    print("=" * 70)

    print(
        f"Queries:     "
        f"{len(EVALUATION_QUERIES)}"
    )

    print(
        f"Top-K values: "
        f"{TOP_K_VALUES}"
    )

    print(
        f"Successful:  "
        f"{successful}"
    )

    print(
        f"Failed:      "
        f"{failed}"
    )

    print(
        f"\nResults saved to:\n"
        f"{RESULTS_FILE}"
    )