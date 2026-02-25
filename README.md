# RAG Pipeline — PDF Question Answering

A Retrieval-Augmented Generation (RAG) system that lets you ask natural language questions against any PDF document. It uses OpenAI embeddings for semantic search and GPT-4o-mini to generate answers grounded in the document.

---

## How It Works

```
PDF
 └─ Extract text per page          →  page_texts[] + full_text
     └─ Sliding window chunking    →  chunks[] + chunk_metadata[]
         └─ OpenAI ada-002 embed   →  float32 vectors (1536-dim)
             ├─ FAISS index        →  index.faiss
             ├─ Chunk text         →  chunks.pkl
             └─ Raw vectors        →  embeddings.npy

Question (at query time)
 └─ OpenAI ada-002 embed   →  query vector
     └─ FAISS search        →  top 12 matching chunks
         └─ GPT-4o-mini     →  final answer
```

---

## Project Structure

```
.
├── data/
│   └── input.pdf          # Your source PDF (required)
├── rag.py                 # Main pipeline script
├── rag.log                # Auto-generated log file
├── index.faiss            # Generated: FAISS vector index
├── chunks.pkl             # Generated: chunk text + metadata
├── embeddings.npy         # Generated: raw embedding vectors
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install openai faiss-cpu PyPDF2 numpy python-dotenv
```

> Use `faiss-gpu` instead of `faiss-cpu` if you have a CUDA-capable GPU.

### 2. Set your OpenAI API key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

### 3. Add your PDF

Place your PDF at `data/input.pdf`. Create the folder if it doesn't exist:

```bash
mkdir data
cp your_document.pdf data/input.pdf
```

---

## Usage

```bash
python rag.py
```

On first run, the pipeline will:
1. Extract text from every page of the PDF
2. Split it into overlapping chunks (500 chars, 100 char overlap)
3. Embed each chunk using `text-embedding-ada-002`
4. Save `index.faiss`, `chunks.pkl`, and `embeddings.npy`

On subsequent runs, the existing index is loaded directly — no re-embedding.

### Example session

```
RAG CLI Ready. Type your question or 'exit'.

>> What are the main findings of the report?
The report concludes that...

>> What methodology was used?
The study employed...

>> exit
```

---

## Generated Files

| File | Description |
|---|---|
| `index.faiss` | FAISS vector index used for similarity search |
| `chunks.pkl` | Chunk text + estimated page + start position |
| `embeddings.npy` | Raw float32 embedding matrix (1536-dim per chunk) |
| `rag.log` | Full timestamped log of every run |

To force a full rebuild (re-embed from scratch), delete the generated files:

```bash
rm index.faiss chunks.pkl embeddings.npy
python rag.py
```

---

## Configuration

Edit these constants at the top of `rag.py`:

| Variable | Default | Description |
|---|---|---|
| `PDF_PATH` | `data/input.pdf` | Path to your source PDF |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between consecutive chunks |
| `TOP_K` | `12` | Number of chunks retrieved per query |

---

## Logging

All activity is logged to both the console and `rag.log` with timestamps:

```
2025-02-26 10:30:01 [INFO]    RAG pipeline starting up
2025-02-26 10:30:01 [INFO]    ── STEP 1: PDF Extraction ──
2025-02-26 10:30:02 [INFO]    PDF loaded — total pages: 42
2025-02-26 10:30:03 [INFO]    Extraction done — 41 pages extracted, 1 skipped
2025-02-26 10:30:03 [INFO]    ── STEP 2: Chunking ────────
2025-02-26 10:30:03 [INFO]    Chunking done — 187 chunks created
2025-02-26 10:30:03 [INFO]    ── STEP 3: Embedding ───────
2025-02-26 10:30:45 [INFO]    Progress: 187 / 187 chunks embedded (42.1s elapsed)
2025-02-26 10:30:45 [INFO]    ── STEP 4: Building FAISS Index ─
2025-02-26 10:30:45 [INFO]    FAISS index built — 187 vectors, dimension=1536
2025-02-26 10:30:45 [INFO]    ── STEP 5: Saving Files ────
2025-02-26 10:30:45 [INFO]    Saved: index.faiss
2025-02-26 10:30:45 [INFO]    Saved: chunks.pkl (187 chunk records)
2025-02-26 10:30:45 [INFO]    Saved: embeddings.npy (shape=(187, 1536))
```

To enable verbose per-chunk debug logs, change the log level in `rag.py`:

```python
logging.basicConfig(level=logging.DEBUG, ...)
```

---

## Troubleshooting

**`index.faiss` not created**
The build is skipped if both `index.faiss` and `chunks.pkl` already exist. Delete them and re-run to force a rebuild.

**`FileNotFoundError: PDF not found`**
Make sure your PDF is placed at `data/input.pdf` (or update `PDF_PATH` in the config).

**OpenAI API errors**
Check that your `.env` file contains a valid `OPENAI_API_KEY`. Failed chunks are zero-filled and logged as `[ERROR]` in `rag.log`.

**Answer says "Not found in the provided document"**
Try rephrasing your question, or lower `CHUNK_SIZE` so chunks are more focused, or raise `TOP_K` to retrieve more context.

---

## Dependencies

| Package | Purpose |
|---|---|
| `openai` | Embeddings (`ada-002`) and chat completions (`gpt-4o-mini`) |
| `faiss-cpu` | Vector similarity search |
| `PyPDF2` | PDF text extraction |
| `numpy` | Embedding matrix operations |
| `python-dotenv` | Loading `.env` API keys |