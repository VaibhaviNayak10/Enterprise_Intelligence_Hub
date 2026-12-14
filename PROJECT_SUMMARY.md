# Enterprise Intelligence Hub - Project Summary

## Project Goal

The project is a **local Retrieval-Augmented Generation (RAG) system** that answers questions using enterprise documents. It loads company documents, finds relevant text using semantic search, and sends that context to a local/small language model.

## Current Architecture

```text
User Question
      |
      v
Document Loading
TXT / PDF / DOCX
      |
      v
Text Cleaning
      |
      v
700-character Chunking
with 100-character overlap
      |
      v
Sentence Embeddings
all-MiniLM-L6-v2
      |
      v
Cosine-Similarity Search
Top 3 Matching Chunks
      |
      v
Context Construction
      |
      v
Llama / SLM Prompt
      |
      v
Final Answer
```

## Implemented Components

### 1. Document Ingestion

Implemented in `src/ingestion/document_loader.py`.

Supported formats:

- `.txt`
- `.pdf`
- `.docx`

It currently:

- Finds the project's `data/documents` directory.
- Extracts text from every supported document.
- Normalizes line endings and whitespace.
- Removes excessive blank lines.
- Splits text into chunks of approximately 700 characters.
- Uses 100-character overlap between chunks.
- Skips unsupported or empty files.
- Adds the source filename to each chunk.

The loader produces dictionaries in this format:

```python
{
    "text": "Chunk content",
    "source": "leave_policy.txt"
}
```

### 2. Source Documents

Available in `data/documents`:

- Employee handbook
- HR policy PDF
- Leave policy
- Reimbursement policy

The document loader test successfully loaded **62 text chunks** using the project virtual environment.

### 3. Semantic Search

Implemented in `src/retrieval/semantic_search.py`.

It uses:

- `sentence-transformers`
- Model: `all-MiniLM-L6-v2`
- NumPy
- Scikit-learn cosine similarity

Process:

1. Convert every document chunk into an embedding.
2. Convert the user question into an embedding.
3. Compare the question embedding with all document embeddings.
4. Rank chunks using cosine similarity.
5. Return the top three results by default.

Each result contains:

```python
{
    "source": "filename",
    "content": "matching text",
    "score": 0.85
}
```

### 4. RAG Question-Answer Flow

Implemented in `src/main.py`.

The application:

- Loads and chunks documents once at startup.
- Generates document embeddings once.
- Runs an interactive command-line question loop.
- Retrieves the three most relevant chunks.
- Builds a context containing source names and content.
- Sends the context and question to `generate_response()`.
- Displays the answer.
- Stops when the user enters `exit`.

The prompt instructs the model to:

- Use only the supplied context.
- Answer as an enterprise AI assistant.
- Say that it lacks enough information when the context cannot answer the question.

### 5. Dependencies

`requirements.txt` includes:

- ChromaDB
- LangChain text splitters
- PyPDF
- python-docx
- SentenceTransformers
- Transformers
- PyTorch
- Scikit-learn
- NumPy
- Additional supporting packages

## Recent Git History

- **Commit f3eb560:** Integrated the Llama/SLM answer stage after semantic search.
- **Commit dc713f0:** Added semantic paragraph retrieval using embeddings and cosine similarity.
- Earlier work added `.gitignore`, source documents, and the initial semantic-search implementation.

## Current Worktree Status

Uncommitted or newly created items:

- `src/ingestion/document_loader.py` has been modified.
- `requirements.txt` has been modified.
- `src/vectorstore/chroma_store.py` exists but is only a 5-line import/placeholder:
  - imports ChromaDB
  - assigns a project root path
  - contains no collection or persistence implementation
- `test_loader.py` is a simple document-loader verification script.

## Known Gaps and Risks

- `src/llm.py` is missing, but `src/main.py` imports `generate_response` from it. Therefore, the complete application cannot run until this module is implemented or restored.
- ChromaDB is installed, but semantic search currently uses in-memory NumPy embeddings rather than ChromaDB storage.
- Document embeddings are recalculated every time the application starts.
- No threshold is applied to retrieval results, so the three closest chunks are always returned.
- No automated test suite or README exists.
- The system currently runs as a command-line application, not a web or API application.
- The project virtual environment is `.venv`; the system Python was missing `pypdf`, so commands should use:

```text
.venv\Scripts\python.exe
```

## Project Status

The project has a working document-ingestion and semantic-retrieval foundation:

- 62 test chunks loaded successfully.
- TXT, PDF, and DOCX extraction is implemented.
- Embedding and cosine-similarity retrieval is implemented.
- RAG prompt construction and an interactive CLI flow are implemented.

The remaining primary integration work is completing the LLM module and deciding whether embeddings and document data should be persisted in ChromaDB.
