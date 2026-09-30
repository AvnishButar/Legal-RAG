import pymupdf
import re


def extract_text_from_pdf(pdf_path):

    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        if text.strip():

            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    document.close()

    return pages


def clean_text(text):

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    text = re.sub(
        r"\s+([,.!?;:])",
        r"\1",
        text
    )

    return text.strip()


def chunk_document(
    pages,
    chunk_size=1200,
    overlap=200
):
    """
    Create chunks while preserving page information.
    """

    chunks = []

    for page_data in pages:

        page_number = page_data["page"]

        text = clean_text(
            page_data["text"]
        )

        start = 0
        text_length = len(text)

        while start < text_length:

            end = min(
                start + chunk_size,
                text_length
            )

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append({
                    "page": page_number,
                    "text": chunk_text.strip()
                })

            if end >= text_length:
                break

            start = end - overlap

    return chunks


def get_document_chunks(pdf_path):

    pages = extract_text_from_pdf(
        pdf_path
    )

    chunks = chunk_document(
        pages
    )

    return chunks