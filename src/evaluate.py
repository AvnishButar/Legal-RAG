from pathlib import Path
from rouge_score import rouge_scorer
from bert_score import score
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os
import csv
import time
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from Hybrid import retrieve_for_summary
from llm import generate_judgment_summary

EMBEDDING_MODEL = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("NEON_DB_URL")

if not DATABASE_URL:
    raise ValueError("NEON_DB_URL not found in .env")

# Use Psycopg 3 instead of psycopg2
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgresql://",
        "postgresql+psycopg://",
        1
    )

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)

RESULTS_FILE = PROJECT_ROOT / "evaluation_results.csv"


# ============================================================
# GET ALL JUDGMENT IDs WITH GOLD SUMMARIES
# ============================================================

def get_all_judgment_ids():

    query = text("""
        SELECT DISTINCT judgment_id
        FROM gold_summaries
        ORDER BY judgment_id
    """)

    with engine.connect() as connection:
        rows = connection.execute(query).fetchall()

    return [row[0] for row in rows]


# ============================================================
# GET GOLD SUMMARY
# ============================================================

def get_gold_summary(judgment_id):

    query = text("""
        SELECT
            judgment_id,
            gold_summary
        FROM gold_summaries
        WHERE judgment_id = :judgment_id
        LIMIT 1
    """)

    with engine.connect() as connection:

        row = connection.execute(
            query,
            {"judgment_id": judgment_id}
        ).mappings().first()

    if not row:
        return None

    return row["gold_summary"]

def calculate_cosine_similarity(
    gold_summary,
    generated_summary
):
    embeddings = EMBEDDING_MODEL.encode(
        [
            gold_summary,
            generated_summary
        ],
        normalize_embeddings=True
    )

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return float(similarity)
# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(generated_summary, gold_summary):

    # --------------------------------------------------------
    # ROUGE
    # --------------------------------------------------------

    rouge = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    rouge_scores = rouge.score(
        gold_summary,
        generated_summary
    )

    # --------------------------------------------------------
    # BERTScore
    # --------------------------------------------------------

    precision, recall, f1 = score(
        [generated_summary],
        [gold_summary],
        lang="en",
        verbose=False
    )

    return {
        "rouge1": rouge_scores["rouge1"].fmeasure,
        "rouge2": rouge_scores["rouge2"].fmeasure,
        "rougeL": rouge_scores["rougeL"].fmeasure,
        "bertscore_precision": precision.item(),
        "bertscore_recall": recall.item(),
        "bertscore_f1": f1.item()
    }


# ============================================================
# EVALUATE ONE JUDGMENT
# ============================================================

def evaluate_judgment(judgment_id):

    print("\n" + "=" * 70)
    print(f"EVALUATING JUDGMENT {judgment_id}")
    print("=" * 70)

    start_time = time.time()

    # --------------------------------------------------------
    # 1. Get gold summary
    # --------------------------------------------------------

    gold_summary = get_gold_summary(judgment_id)

    if not gold_summary:
        print("No gold summary found.")
        return None

  
    # --------------------------------------------------------
    # 2. Retrieve important chunks
    # --------------------------------------------------------


    retrieved_chunks = retrieve_for_summary(
        judgment_id=judgment_id,
        top_k=8
    )

    if not retrieved_chunks:
        print("No chunks retrieved.")
        return None



    # --------------------------------------------------------
    # 3. Generate summary using Llama
    # --------------------------------------------------------


    generated_summary = generate_judgment_summary(
        judgment_id=judgment_id,
        retrieved_chunks=retrieved_chunks
    )

    if not generated_summary:
        print("No generated summary.")
        return None

    print(
        f"Generated summary length: "
        f"{len(generated_summary)} characters"
    )

    # --------------------------------------------------------
    # 4. Calculate metrics
    # --------------------------------------------------------

    print("\nCalculating ROUGE and BERTScore...")

    metrics = calculate_metrics(
        generated_summary,
        gold_summary
    )
    
    cosine_score = calculate_cosine_similarity(
    gold_summary,
    generated_summary
    )

    elapsed = time.time() - start_time

    # --------------------------------------------------------
    # 5. Display metrics
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("RESULTS")
    print("-" * 70)

    print(f"ROUGE-1:          {metrics['rouge1']:.4f}")
    print(f"ROUGE-2:          {metrics['rouge2']:.4f}")
    print(f"ROUGE-L:          {metrics['rougeL']:.4f}")
    print(
        f"BERTScore P:      "
        f"{metrics['bertscore_precision']:.4f}"
    )
    print(
        f"BERTScore R:      "
        f"{metrics['bertscore_recall']:.4f}"
    )
    print(
        f"BERTScore F1:     "
        f"{metrics['bertscore_f1']:.4f}"
    )

    print(f"Time:              {elapsed:.2f} seconds")

    return {
        "judgment_id": judgment_id,
        "rouge1": metrics["rouge1"],
        "rouge2": metrics["rouge2"],
        "rougeL": metrics["rougeL"],
        "bertscore_precision": metrics["bertscore_precision"],
        "bertscore_recall": metrics["bertscore_recall"],
        "bertscore_f1": metrics["bertscore_f1"],
        "generation_time_seconds": elapsed,
        "cosine_similarity": cosine_score,
        
    }


# ============================================================
# SAVE RESULT TO CSV
# ============================================================

def save_result(result):

    file_exists = RESULTS_FILE.exists()

    fieldnames = [
        "judgment_id",
        "rouge1",
        "rouge2",
        "rougeL",
        "bertscore_precision",
        "bertscore_recall",
        "bertscore_f1",
        "generation_time_seconds",
        "cosine_similarity"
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
# MAIN - EVALUATE ALL GOLD SUMMARIES
# ============================================================

if __name__ == "__main__":

    judgment_ids = get_all_judgment_ids()

    print("\n" + "=" * 70)
    print("LEGAL RAG EVALUATION")
    print("=" * 70)

    print(
        f"\nTotal judgments with gold summaries: "
        f"{len(judgment_ids)}"
    )

    print(f"Results will be saved to: {RESULTS_FILE}")

    successful = 0
    failed = 0

    for position, judgment_id in enumerate(
        judgment_ids,
        start=1
    ):

        print(
            f"\n\n[{position}/{len(judgment_ids)}]"
        )

        try:

            result = evaluate_judgment(
                judgment_id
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
                f"\nERROR in judgment "
                f"{judgment_id}: {e}"
            )

            print(
                "Continuing with next judgment..."
            )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)

    print(f"Total judgments: {len(judgment_ids)}")
    print(f"Successful:      {successful}")
    print(f"Failed:          {failed}")

    print(
        f"\nResults saved to:\n"
        f"{RESULTS_FILE}"
    )