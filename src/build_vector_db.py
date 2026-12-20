from pathlib import Path
import hashlib

import chromadb
import ollama
from pypdf import PdfReader


# Project paths
ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "data" / "reports"
CHROMA_DIR = ROOT / "data" / "chroma"

# Model configuration
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
COLLECTION_NAME = "labour_market_reports"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
BATCH_SIZE = 8

BA_URL = (
    "https://statistik.arbeitsagentur.de/Statistikdaten/Detail/"
)


# Document registry
REPORTS = {
    "kb2025-04.pdf": {
        "title": "Regional Labour Market Forecast 2025",
        "publisher": "IAB",
        "report_period": "2025",
        "document_type": "forecast_report",
        "url": "https://doku.iab.de/kurzber/2025/kb2025-04.pdf",
        "page_ranges": None,
    },

    "kb2026-17.pdf": {
        "title": "German Labour Market Forecast 2027",
        "publisher": "IAB",
        "report_period": "2026",
        "document_type": "forecast_report",
        "url": "https://doku.iab.de/kurzber/2026/kb2026-17.pdf",
        "page_ranges": None,
    },

    "Regionale_Arbeitsmarktprognosen_2602.pdf": {
        "title": "Regional Labour Market Forecast September 2026",
        "publisher": "IAB",
        "report_period": "2026-09",
        "document_type": "forecast_report",
        "url": (
            "https://doku.iab.de/arbeitsmarktdaten/"
            "Regionale_Arbeitsmarktprognosen_2602.pdf"
        ),
        "page_ranges": None,
    },

    "monatsbericht-d-0-202412-pdf.pdf": {
        "title": "BA Labour Market Report December 2024",
        "publisher": "Bundesagentur für Arbeit",
        "report_period": "2024-12",
        "document_type": "monthly_analysis",
        "url": (
            BA_URL + "202412/arbeitsmarktberichte/"
            "monatsbericht-monatsbericht/"
            "monatsbericht-d-0-202412-pdf.pdf?__blob=publicationFile"
        ),
        "page_ranges": [(7, 8), (41, 54), (68, 71)],
    },

    "monatsbericht-d-0-202512-pdf.pdf": {
        "title": "BA Labour Market Report December 2025",
        "publisher": "Bundesagentur für Arbeit",
        "report_period": "2025-12",
        "document_type": "monthly_analysis",
        "url": (
            BA_URL + "202512/arbeitsmarktberichte/"
            "monatsbericht-monatsbericht/"
            "monatsbericht-d-0-202512-pdf.pdf?__blob=publicationFile"
        ),
        "page_ranges": [(7, 8), (40, 53), (66, 69)],
    },

    "monatsbericht-d-0-202610-pdf.pdf": {
        "title": "BA Labour Market Report October 2026",
        "publisher": "Bundesagentur für Arbeit",
        "report_period": "2026-10",
        "document_type": "monthly_analysis",
        "url": (
            BA_URL + "202610/arbeitsmarktberichte/"
            "monatsbericht-monatsbericht/"
            "monatsbericht-d-0-202610-pdf.pdf?__blob=publicationFile"
        ),
        "page_ranges": [(6, 19), (40, 43)],
    },
}


def chunk_text(text):
    """Split text into overlapping chunks."""

    words = text.split()
    chunks = []

    for start in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):

        chunk = words[start:start + CHUNK_SIZE]

        if chunk:
            chunks.append(" ".join(chunk))

        if start + CHUNK_SIZE >= len(words):
            break

    return chunks


def extract_documents():
    """Extract text and metadata from PDF reports."""

    documents = []

    for filename, info in REPORTS.items():

        pdf_path = REPORTS_DIR / filename

        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing PDF: {filename}")

        reader = PdfReader(pdf_path)

        print(f"\nProcessing: {filename}", flush=True)

        document_count = 0

        for page_number, page in enumerate(reader.pages, start=1):

            # Use selected pages for large BA reports
            page_ranges = info["page_ranges"]

            if page_ranges and not any(
                start <= page_number <= end
                for start, end in page_ranges
            ):
                continue

            text = page.extract_text() or ""

            if not text.strip():
                continue

            for chunk_number, chunk in enumerate(
                chunk_text(text), start=1
            ):

                identifier = (
                    f"{filename}:{page_number}:"
                    f"{chunk_number}:{chunk}"
                )

                document_id = hashlib.sha256(
                    identifier.encode("utf-8")
                ).hexdigest()

                documents.append({
                    "id": document_id,
                    "text": chunk,
                    "metadata": {
                        "source": filename,
                        "title": info["title"],
                        "publisher": info["publisher"],
                        "report_period": info["report_period"],
                        "document_type": info["document_type"],
                        "url": info["url"],
                        "page": page_number,
                        "chunk": chunk_number,
                    },
                })

                document_count += 1

        print(f"Extracted chunks: {document_count}", flush=True)

    return documents


def build_vector_database():

    documents = extract_documents()

    if not documents:
        raise ValueError("No text chunks extracted.")

    print(f"\nTotal extracted chunks: {len(documents)}")

    # Initialize persistent ChromaDB
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={
            "hnsw": {"space": "cosine"}
        },
    )

    # Identify previously embedded chunks
    existing_ids = set(
        collection.get(include=[])["ids"]
    )

    new_documents = [
        doc for doc in documents
        if doc["id"] not in existing_ids
    ]

    print(f"New chunks to embed: {len(new_documents)}")

    # Generate embeddings in batches
    for start in range(0, len(new_documents), BATCH_SIZE):

        batch = new_documents[start:start + BATCH_SIZE]

        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=[doc["text"] for doc in batch],
        )

        embeddings = response.embeddings

        # Store embeddings, text and metadata
        collection.upsert(
            ids=[doc["id"] for doc in batch],
            documents=[doc["text"] for doc in batch],
            embeddings=embeddings,
            metadatas=[doc["metadata"] for doc in batch],
        )

        print(
            f"Embedded "
            f"{min(start + BATCH_SIZE, len(new_documents))}"
            f"/{len(new_documents)} chunks",
            flush=True,
        )

    # Remove obsolete chunks after successful indexing
    current_ids = {doc["id"] for doc in documents}
    obsolete_ids = existing_ids - current_ids

    if obsolete_ids:
        collection.delete(ids=list(obsolete_ids))

    # Display indexing results
    print("\nVector database created successfully.")
    print(f"Total stored chunks: {collection.count()}")
    print(f"Database location: {CHROMA_DIR}")


if __name__ == "__main__":
    build_vector_database()