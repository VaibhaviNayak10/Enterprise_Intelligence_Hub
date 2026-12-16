from pathlib import Path
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re
import hashlib
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

# Find project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_FOLDER = PROJECT_ROOT / "data" / "documents"

# Document metadata configuration
DOCUMENT_METADATA = {
    "leave_policy.txt": {
        "department": "HR",
        "category": "Leave Policy",
        "document_type": "policy"
    },

    "hr_policy.pdf": {
        "department": "HR",
        "category": "HR Policy",
        "document_type": "policy"
    },

    "employee_handbook.txt": {
        "department": "HR",
        "category": "Employee Handbook",
        "document_type": "handbook"
    },

    "reimbursement_policy.txt": {
        "department": "Finance",
        "category": "Reimbursement Policy",
        "document_type": "policy"
    }
}


def extract_pdf(file_path):
    reader = PdfReader(file_path)
    pages=[]

    for page_number,page in enumerate(reader.pages,start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append({
                "page_number":page_number,
                "text":page_text
            })
    return pages

def extract_text(file_path):
    return file_path.read_text(
        encoding="utf-8"
    )

def extract_docx(file_path):
    document = Document(file_path)
    paragraphs=[]
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            paragraphs.append(paragraph.text)

    return "\n\n".join(paragraphs)

def clean_text(text):

    # Normalize line endings
    text = text.replace("\r\n", "\n")

    # Remove excessive spaces and tabs
    text = re.sub(r'[ \t]+', ' ', text)

    # Join lines belonging to the same paragraph
    text = re.sub(
        r'(?<!\n)\n(?!\n)',
        ' ',
        text
    )

    # Remove excessive blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def generate_document_identity(file_path):
    """
    Generate a stable document ID and content version.
    """

    document_id = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        file_path.name.lower()
    ).strip("_")

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            sha256.update(block)

    document_version = sha256.hexdigest()

    return document_id, document_version


def get_document_metadata(file_name):

    metadata = DOCUMENT_METADATA.get(
        file_name.lower(),
        {
            "department":"General",
            "category":"General Document",
            "document_type":"document"
        }
    )

    return metadata.copy()



def create_chunks(
    text,
    file_path,
    metadata,
    document_id,
    document_version,
    page_number=None
):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    document_chunks = splitter.split_text(text)

    chunks = []

    for chunk_index, chunk in enumerate(document_chunks):

        location = (
            f"page_{page_number}"
            if page_number is not None
            else "document"
        )

        chunk_id = (
            f"{document_id}_{document_version[:12]}_"
            f"{location}_chunk_{chunk_index}"
        )

        chunk_metadata = {
            **metadata,
            "document_id": document_id,
            "document_version": document_version,
            "source": file_path.name,
            "chunk_index": chunk_index
        }

        # ChromaDB metadata should not contain None values.
        if page_number is not None:
            chunk_metadata["page_number"] = page_number

        chunks.append({
            "id": chunk_id,
            "text": chunk,
            "source": file_path.name,
            "metadata": chunk_metadata
        })

    return chunks




def load_documents():

    chunks = []

    if not DOCUMENT_FOLDER.exists():
        raise FileNotFoundError(
            f"Document folder not found: {DOCUMENT_FOLDER}"
        )

    logger.info("Starting document ingestion...")

    for file_path in sorted(DOCUMENT_FOLDER.iterdir()):

        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension not in [".pdf", ".txt", ".docx"]:
            logger.warning(
                "Skipping unsupported file: %s",
                file_path.name
            )
            continue

        try:
            metadata = get_document_metadata(file_path.name)

            document_id, document_version = (
                generate_document_identity(file_path)
            )

            file_chunks = []

            # PDF extraction with page preservation
            if extension == ".pdf":

                pages = extract_pdf(file_path)

                for page in pages:

                    page_text = clean_text(page["text"])

                    if not page_text:
                        continue

                    file_chunks.extend(
                        create_chunks(
                            page_text,
                            file_path,
                            metadata,
                            document_id,
                            document_version,
                            page["page_number"]
                        )
                    )

            # TXT extraction
            elif extension == ".txt":

                text = clean_text(extract_text(file_path))

                if text:
                    file_chunks.extend(
                        create_chunks(
                            text,
                            file_path,
                            metadata,
                            document_id,
                            document_version
                        )
                    )

            # DOCX extraction
            elif extension == ".docx":

                text = clean_text(extract_docx(file_path))

                if text:
                    file_chunks.extend(
                        create_chunks(
                            text,
                            file_path,
                            metadata,
                            document_id,
                            document_version
                        )
                    )

            if not file_chunks:
                logger.warning(
                    "No extractable content found: %s",
                    file_path.name
                )
                continue

            chunks.extend(file_chunks)

            logger.info(
                "Processed %s | Chunks: %d",
                file_path.name,
                len(file_chunks)
            )

        except Exception:
            logger.exception(
                "Failed to process document: %s",
                file_path.name
            )
            continue

    logger.info(
        "Document ingestion completed. Total chunks: %d",
        len(chunks)
    )

    return chunks

