import os
import time
import pickle
import logging
import faiss
import numpy as np
from PyPDF2 import PdfReader
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ----------------------------
# Logging Setup
# ----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("rag.log", encoding="utf-8")
    ]
)
log = logging.getLogger(__name__)

# ----------------------------
# Config
# ----------------------------
PDF_PATH       = "data/input.pdf"
FAISS_INDEX    = "index.faiss"       # vector index for similarity search
CHUNKS_PKL     = "chunks.pkl"        # chunk text + metadata
EMBEDDINGS_NPY = "embeddings.npy"    # raw float vectors (for inspection / rebuilding)

CHUNK_SIZE    = 500
CHUNK_OVERLAP = 100
TOP_K         = 12

# ----------------------------
# STEP 1 — PDF → page_texts + full_text
#
# page_texts : list of { text, page_number }
# full_text  : all pages joined into one string
# ----------------------------
def extract_text_from_pdf(path):
    log.info("── STEP 1: PDF Extraction ──────────────────────")
    log.info("Opening PDF: %s", path)

    if not os.path.exists(path):
        log.error("PDF not found: %s", path)
        raise FileNotFoundError(f"PDF not found: {path}")

    reader    = PdfReader(path)
    total_pg  = len(reader.pages)
    log.info("PDF loaded — total pages in file: %d", total_pg)

    page_texts = []
    skipped    = 0

    for page_number, page in enumerate(reader.pages, start=1):
        raw = page.extract_text()
        if raw and raw.strip():
            page_texts.append({"text": raw, "page_number": page_number})
            log.debug("  Page %d — extracted %d chars", page_number, len(raw))
        else:
            skipped += 1
            log.warning("  Page %d — skipped (no extractable text)", page_number)

    full_text = "\n".join(p["text"] for p in page_texts)

    log.info(
        "Extraction done — %d pages extracted, %d skipped, %d total chars",
        len(page_texts), skipped, len(full_text)
    )
    return page_texts, full_text


# ----------------------------
# STEP 2 — full_text → chunks + chunk_metadata
#
# chunks         : list of chunk strings
# chunk_metadata : list of { estimated_page, start_position }
#
# Sliding window:
#   i=0   → full_text[0:500]
#   i=400 → full_text[400:900]
#   i=800 → full_text[800:1300]  etc.
# ----------------------------
def chunk_text(full_text, page_texts, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    log.info("── STEP 2: Chunking ────────────────────────────")
    log.info("chunk_size=%d, overlap=%d", chunk_size, overlap)

    chunks         = []
    chunk_metadata = []
    total_chars    = len(full_text)
    total_pages    = len(page_texts)
    skipped        = 0
    i              = 0

    while i < total_chars:
        chunk_str = full_text[i: i + chunk_size]

        if len(chunk_str.strip()) > 30:
            # Estimate which page this chunk falls on by character position ratio
            estimated_page = int((i / total_chars) * total_pages) + 1
            estimated_page = min(estimated_page, total_pages)

            chunks.append(chunk_str)
            chunk_metadata.append({
                "estimated_page": estimated_page,
                "start_position": i
            })
            log.debug(
                "  Chunk %d — start=%d, est_page=%d, len=%d",
                len(chunks), i, estimated_page, len(chunk_str)
            )
        else:
            skipped += 1
            log.debug("  Skipped tiny fragment at position %d", i)

        i += chunk_size - overlap

    log.info(
        "Chunking done — %d chunks created, %d tiny fragments skipped",
        len(chunks), skipped
    )
    return chunks, chunk_metadata


# ----------------------------
# STEP 3 — chunks → embeddings (OpenAI text-embedding-ada-002)
#           → FAISS vector index
#           → saved files:
#               index.faiss    (vector index)
#               chunks.pkl     (chunk text + metadata)
#               embeddings.npy (raw float32 vectors)
# ----------------------------
def build_index():
    log.info("════════════════════════════════════════════════")
    log.info("Starting full index build")
    log.info("════════════════════════════════════════════════")
    t_total = time.time()

    # Step 1 — Extract
    page_texts, full_text = extract_text_from_pdf(PDF_PATH)

    # Step 2 — Chunk
    chunks, chunk_metadata = chunk_text(full_text, page_texts)

    # Step 3 — Embed each chunk → vector
    log.info("── STEP 3: Embedding ───────────────────────────")
    log.info("Model: text-embedding-ada-002 | Total chunks: %d", len(chunks))

    embeddings   = []
    embed_errors = 0
    t_embed      = time.time()

    for i, chunk in enumerate(chunks):
        try:
            response  = client.embeddings.create(model="text-embedding-ada-002", input=chunk)
            vector    = response.data[0].embedding   # list of 1536 floats
            embeddings.append(vector)
            log.debug("  Chunk %d embedded — vector dim: %d", i + 1, len(vector))
        except Exception as e:
            embed_errors += 1
            log.error("  Chunk %d embedding failed: %s — using zero vector", i, str(e))
            embeddings.append([0.0] * 1536)

        # Progress every 50 chunks
        if (i + 1) % 50 == 0 or (i + 1) == len(chunks):
            log.info(
                "  Progress: %d / %d chunks embedded (%.1fs elapsed)",
                i + 1, len(chunks), time.time() - t_embed
            )

    if embed_errors:
        log.warning("%d chunk(s) failed to embed — they were zero-filled", embed_errors)

    log.info("Embedding done — total time: %.2fs", time.time() - t_embed)

    # Convert to numpy float32
    embeddings_np = np.array(embeddings, dtype=np.float32)
    log.info(
        "Embedding matrix shape: %s (chunks × vector_dim)",
        str(embeddings_np.shape)
    )

    # L2-normalise so dot product = cosine similarity
    faiss.normalize_L2(embeddings_np)

    # Build FAISS IndexFlatIP (inner product on normalised vectors = cosine similarity)
    log.info("── STEP 4: Building FAISS Index ─────────────────")
    index = faiss.IndexFlatIP(embeddings_np.shape[1])
    index.add(embeddings_np)
    log.info(
        "FAISS index built — %d vectors, dimension=%d",
        index.ntotal, embeddings_np.shape[1]
    )

    # ── Save index.faiss ──
    log.info("── STEP 5: Saving Files ─────────────────────────")
    faiss.write_index(index, FAISS_INDEX)
    log.info("Saved: %s  (FAISS vector index)", FAISS_INDEX)

    # ── Save chunks.pkl ──
    # Each entry: { chunk, estimated_page, start_position }
    pkl_data = [
        {
            "chunk":          chunk,
            "estimated_page": meta["estimated_page"],
            "start_position": meta["start_position"]
        }
        for chunk, meta in zip(chunks, chunk_metadata)
    ]
    with open(CHUNKS_PKL, "wb") as f:
        pickle.dump(pkl_data, f)
    log.info("Saved: %s  (%d chunk records)", CHUNKS_PKL, len(pkl_data))

    # ── Save embeddings.npy ──
    np.save(EMBEDDINGS_NPY, embeddings_np)
    log.info("Saved: %s  (raw float32 vectors, shape=%s)", EMBEDDINGS_NPY, str(embeddings_np.shape))

    log.info("════════════════════════════════════════════════")
    log.info("Index build complete — total time: %.2fs", time.time() - t_total)
    log.info("════════════════════════════════════════════════")


# ----------------------------
# Load saved files
# ----------------------------
def load_index():
    log.info("Loading index files...")

    for path in [FAISS_INDEX, CHUNKS_PKL]:
        if not os.path.exists(path):
            log.error("Required file missing: %s", path)
            raise FileNotFoundError(f"Missing: {path} — run build_index() first.")

    index = faiss.read_index(FAISS_INDEX)
    log.info("Loaded: %s — %d vectors, dim=%d", FAISS_INDEX, index.ntotal, index.d)

    with open(CHUNKS_PKL, "rb") as f:
        chunks_data = pickle.load(f)
    log.info("Loaded: %s — %d chunk records", CHUNKS_PKL, len(chunks_data))

    return index, chunks_data


# ----------------------------
# Search
# question → vector → FAISS search → top_k chunks
# ----------------------------
def search(query, index, chunks_data, top_k=TOP_K):
    log.info("── Search ───────────────────────────────────────")
    log.info("Query: '%s'  |  top_k=%d", query, top_k)
    t0 = time.time()

    # Embed the question using the same model
    try:
        response = client.embeddings.create(model="text-embedding-ada-002", input=query)
        q_vector = np.array([response.data[0].embedding], dtype=np.float32)
        log.debug("Query vector shape: %s", str(q_vector.shape))
    except Exception as e:
        log.error("Failed to embed query: %s", str(e))
        raise

    faiss.normalize_L2(q_vector)
    distances, indices = index.search(q_vector, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        entry = chunks_data[idx]
        results.append({
            "rank":           rank,
            "score":          float(score),
            "chunk":          entry["chunk"],
            "estimated_page": entry["estimated_page"],
            "start_position": entry["start_position"]
        })
        log.debug(
            "  Rank %d — score=%.4f, page=%d, start=%d",
            rank, score, entry["estimated_page"], entry["start_position"]
        )

    log.info(
        "Search done in %.3fs — best score=%.4f, worst score=%.4f",
        time.time() - t0, results[0]["score"], results[-1]["score"]
    )
    return results


# ----------------------------
# Generate answer with GPT
# ----------------------------
def generate_answer(question, results):
    log.info("── Generate Answer ──────────────────────────────")
    log.info("Calling gpt-4o-mini with %d retrieved chunks...", len(results))
    t0 = time.time()

    context = ""
    for r in results:
        context += f"[Passage {r['rank']} | Estimated Page {r['estimated_page']}]\n{r['chunk']}\n\n"

    prompt = f"""You are a document analysis assistant.

Use ONLY the passages below to answer the question.
- Give a direct, detailed, and complete answer.
- For each item (element, claim, feature, step), explain WHAT IT IS and WHAT IT DOES — not just its name or code.
- Do not just list labels or codes — describe them fully in plain language.
- Do not mention scores or passage numbers.
- If not found, say exactly: "Not found in the provided document."

Passages:
{context}

Question: {question}

Answer:"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a precise document analyst. Always describe elements fully. Never list codes without explanation. Answer only from the given context."},
                {"role": "user",   "content": prompt}
            ],
            temperature=0.1
        )
    except Exception as e:
        log.error("GPT completion failed: %s", str(e))
        raise

    answer      = response.choices[0].message.content
    tokens_used = response.usage.total_tokens if response.usage else "N/A"

    log.info(
        "Answer generated in %.3fs — tokens used: %s, answer length: %d chars",
        time.time() - t0, tokens_used, len(answer)
    )
    return answer


# ----------------------------
# CLI
# ----------------------------
if __name__ == "__main__":
    log.info("RAG pipeline starting up")
    log.info(
        "Will use files: %s | %s | %s",
        FAISS_INDEX, CHUNKS_PKL, EMBEDDINGS_NPY
    )

    if not os.path.exists(FAISS_INDEX) or not os.path.exists(CHUNKS_PKL):
        log.info("Index not found — building from scratch")
        build_index()
    else:
        log.info("Existing index found — skipping build")

    index, chunks_data = load_index()
    print("\nRAG CLI Ready. Type your question or 'exit'.\n")

    while True:
        question = input(">> ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit", "bye", "q"):
            log.info("User exited")
            break

        try:
            results = search(question, index, chunks_data)
            answer  = generate_answer(question, results)
            print(f"\n{answer}\n")
        except Exception as e:
            log.error("Unhandled error: %s", str(e))
            print(f"\n[Error] {e}\n")