from pathlib import Path
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re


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

def create_chunks(text, file_path, metadata, page_number=None):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    document_chunks = splitter.split_text(text)

    chunks = []

    for chunk_id, chunk in enumerate(document_chunks):

        chunks.append({

            "text": chunk,

            "source": file_path.name,

            "metadata": {
                **metadata,
                "page_number": page_number,
                "chunk_id": chunk_id
            }

        })

    return chunks


def load_documents():

    chunks = []

    if not DOCUMENT_FOLDER.exists():

        raise FileNotFoundError(
            f"Document folder not found: {DOCUMENT_FOLDER}"
        )

    print("Loading documents...")

    for file_path in sorted(DOCUMENT_FOLDER.iterdir()):

        if not file_path.is_file():
            continue

        metadata = get_document_metadata(file_path.name)

        # PDF extraction: preserve individual pages
        if file_path.suffix.lower() == ".pdf":

            pages = extract_pdf(file_path)

            for page in pages:

                page_text = clean_text(page["text"])

                if not page_text:
                    continue

                page_chunks = create_chunks(
                    page_text,
                    file_path,
                    metadata,
                    page["page_number"]
                )

                chunks.extend(page_chunks)

        # TXT extraction
        elif file_path.suffix.lower() == ".txt":

            text = clean_text(extract_text(file_path))

            if text:

                chunks.extend(
                    create_chunks(
                        text,
                        file_path,
                        metadata
                    )
                )

        # DOCX extraction
        elif file_path.suffix.lower() == ".docx":

            text = clean_text(extract_docx(file_path))

            if text:

                chunks.extend(
                    create_chunks(
                        text,
                        file_path,
                        metadata
                    )
                )

        else:

            print(f"Skipping unsupported file: {file_path.name}")
            continue

        print(f"Processed: {file_path.name}")

    print(f"Total chunks loaded: {len(chunks)}")

    return chunks
