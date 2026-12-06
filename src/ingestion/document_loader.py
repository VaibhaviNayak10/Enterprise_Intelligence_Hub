
from pathlib import Path
from pypdf import PdfReader
import re


# Find project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_FOLDER = PROJECT_ROOT / "data" / "documents"


def load_documents():

    chunks = []

    if not DOCUMENT_FOLDER.exists():
        raise FileNotFoundError(
            f"Document folder not found: {DOCUMENT_FOLDER}"
        )

    print("Loading documents...")

    for file_path in sorted(DOCUMENT_FOLDER.iterdir()):

        text = ""

        # Read TXT files
        if file_path.suffix.lower() == ".txt":

            text = file_path.read_text(
                encoding="utf-8"
            )

        # Read PDF files
        elif file_path.suffix.lower() == ".pdf":

            reader = PdfReader(file_path)

            text = "\n\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            # Join lines belonging to the same paragraph
            text = re.sub(
                r'(?<!\n)\n(?!\n)',
                ' ',
                text
            )

        else:
            continue

        # Split into paragraphs
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r'\n\s*\n', text)
            if paragraph.strip()
        ]

        # Store chunks
        for paragraph in paragraphs:

            chunks.append({
                "text": paragraph,
                "source": file_path.name
            })

    print(f"Total chunks loaded: {len(chunks)}")

    return chunks
