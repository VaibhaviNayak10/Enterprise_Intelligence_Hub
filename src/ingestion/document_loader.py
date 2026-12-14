from pathlib import Path
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re


# Find project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_FOLDER = PROJECT_ROOT / "data" / "documents"

def extract_pdf(file_path):
    reader = PdfReader(file_path)
    pages=[]

    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text)
    return "\n\n".join(pages)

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
        
        text = ""

        # Read TXT files
        if file_path.suffix.lower() == ".txt":

            text = extract_text(file_path)

        # Read PDF files
        elif file_path.suffix.lower() == ".pdf":

            

            text = extract_pdf(file_path)

        elif file_path.suffix.lower() ==".docx":
            text=extract_docx(file_path)

        else:
            print(f"Skipping unsupported file : {file_path.name}")
            continue

        text = clean_text(text)
        if not text:
            print(f"No text extracted: {file_path.name}")
            continue
        # Split into paragraphs
        # Split document into meaningful chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        document_chunks = splitter.split_text(text)

        # Store chunks
        for chunk in document_chunks:

            chunks.append({
                "text": chunk,
                "source": file_path.name
            })
        print(f"Processed: {file_path.name}")


    print(f"Total chunks loaded: {len(chunks)}")

    return chunks
