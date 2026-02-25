# 📄 PDF RAG CLI — Document Q&A with FAISS + GPT

A local Retrieval-Augmented Generation (RAG) pipeline that lets you ask natural language questions about any PDF document. It uses FAISS for fast semantic search and GPT-4o-mini to generate detailed, grounded answers.

---

## 🚀 Features

- **PDF ingestion** — extracts and chunks text from any PDF
- **Semantic search** — embeds chunks using `BAAI/bge-small-en-v1.5` and indexes with FAISS
- **Accurate retrieval** — BGE embeddings with separate query/document prefixes for better precision
- **GPT-powered answers** — uses `gpt-4o-mini` to generate clear, detailed answers from retrieved passages
- **Persistent index** — FAISS index is saved to disk and reused across sessions
- **Interactive CLI** — simple question-answer loop in your terminal

---

## 🗂️ Project Structure

```
.
├── data/
│   └── input.pdf        # Your source PDF goes here
├── index.faiss           # Generated FAISS index (auto-created)
├── metadata.npy          # Chunk metadata (auto-created)
├── main.py               # Main RAG script
├── .env                  # Your OpenAI API key
└── README.md
```

---

## ⚙️ Setup

### 1. Clone & install dependencies

```bash
pip install faiss-cpu sentence-transformers openai PyPDF2 python-dotenv numpy
```

> For GPU support, replace `faiss-cpu` with `faiss-gpu`.

### 2. Add your OpenAI API key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

### 3. Add your PDF

Place your PDF at `data/input.pdf`, or update the `PDF_PATH` constant in the script.

---

## 🖥️ Usage

```bash
python main.py
```

On first run, it will:
1. Extract text from the PDF
2. Chunk and embed the text
3. Build and save the FAISS index

On subsequent runs, the saved index is loaded directly.

Once ready, type your question at the `>>` prompt:

```
RAG CLI Ready. Type your question or 'exit'.

>> What are the main elements described in the document?
```

Type `exit`, `quit`, `q`, or `bye` to stop.

---

## 🔧 Configuration

All key parameters are at the top of `main.py`:

| Parameter | Default | Description |
|---|---|---|
| `PDF_PATH` | `data/input.pdf` | Path to your source PDF |
| `CHUNK_SIZE` | `1400` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `12` | Number of passages retrieved per query |

---

## 🧠 Model Details

| Component | Model | Notes |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` | Fast, highly accurate; uses separate query/doc prefixes |
| Generation | `gpt-4o-mini` | Cost-efficient with strong instruction-following |
| Vector Store | FAISS `IndexFlatIP` | Inner product search over L2-normalized vectors |

---

## 📝 Notes

- The index is rebuilt only if `index.faiss` or `metadata.npy` are missing. Delete them to force a rebuild after changing your PDF.
- Answers are strictly grounded in the retrieved passages — the model will say *"Not found in the provided document."* if the answer isn't there.
- BGE models require different prefixes for queries vs. documents; this is handled automatically.