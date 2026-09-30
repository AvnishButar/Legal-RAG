import time
import ollama


MODEL_NAME = "llama3.2:3b"


def generate_judgment_summary(
    judgment_id,
    retrieved_chunks
):

    # --------------------------------------------------------
    # Build context from retrieved chunks
    # --------------------------------------------------------

    context_parts = []
    for i, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        if chunk["source"] == "judgment":
            context_parts.append(
                f"""
SOURCE {i}
SOURCE TYPE: JUDGMENT

JUDGMENT ID: {judgment_id}
CHUNK INDEX: {chunk['data']['chunk_index']}

{chunk['content']}
"""
            )

        elif chunk["source"] == "legal_corpus":
            data = chunk["data"]
            context_parts.append(
                f"""
SOURCE {i}
SOURCE TYPE: LEGAL CORPUS

STATUTE: {data['source_document']}
SECTION: {data['section_number']}
TITLE: {data['title']}

{chunk['content']}
"""
            )

    context = "\n".join(
        context_parts
    )


    # --------------------------------------------------------
    # Prompt
    # --------------------------------------------------------

    prompt = f"""
You are a legal judgment summarization assistant.

Generate a concise and accurate summary of the
following legal judgment.

Use ONLY the retrieved portions of the judgment
provided below.

Rules:

1. Do not use outside knowledge.
2. Do not invent facts.
3. Do not invent legal provisions or conclusions.
4. Preserve the important facts of the case.
5. Identify the main legal issue.
6. Summarize the court's reasoning.
7. State the final decision or holding.
8. Do not include information that is not supported
   by the retrieved judgment text.
9. If the retrieved text does not provide enough
   information for a particular part of the summary,
   do not invent it.
10. Keep the summary concise.

Use this structure:

Case Background:
Main Legal Issue:
Court's Reasoning:
Final Decision:

JUDGMENT ID:
{judgment_id}

RETRIEVED JUDGMENT CONTENT:

{context}

SUMMARY:
"""


    # --------------------------------------------------------
    # Generate with Llama
    # --------------------------------------------------------

    print(
        f"\nGenerating summary for Judgment {judgment_id}..."
    )

    print(
        f"Context length: {len(context)} characters"
    )

    start_time = time.time()

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    elapsed = time.time() - start_time

    summary = response["message"]["content"]

    print(
        f"Llama generation time: {elapsed:.2f} seconds"
    )

    print(
        f"Summary length: {len(summary)} characters"
    )

    return summary