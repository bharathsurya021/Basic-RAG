import os
import faiss
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ----------------------------
# Config
# ----------------------------
PDF_PATH    = "data/input.pdf"
INDEX_FILE  = "index.faiss"
META_FILE   = "metadata.npy"

# ONLY change from v1: better model + slightly smaller chunks
CHUNK_SIZE    = 1400    # characters (v1 was 1400 — too large, buries the answer)
CHUNK_OVERLAP = 200
TOP_K         = 12     # retrieve more so multi-page element lists are fully covered

# ----------------------------
# Load Model
# UPGRADE: bge-small is nearly as fast as MiniLM but far more accurate
# Drop-in replacement — no other code changes needed
# ----------------------------
print("Loading embedding model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")  # was: all-MiniLM-L6-v2

# ----------------------------
# PDF Extraction (same as v1)
# ----------------------------
def extract_text_from_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

# ----------------------------
# Chunking (same sliding window as v1, smaller size)
# ----------------------------
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if len(chunk) > 30:          # skip tiny fragments
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

# ----------------------------
# Build FAISS Index
# ----------------------------
def build_index():
    print("Extracting text from PDF...")
    text = extract_text_from_pdf(PDF_PATH)

    print("Chunking text...")
    chunks = chunk_text(text)
    print(f"Total chunks: {len(chunks)}")

    print("Generating embeddings...")
    # BGE needs a query prefix — for documents use "Represent this:"
    doc_texts = [f"Represent this document for retrieval: {c}" for c in chunks]
    embeddings = model.encode(doc_texts, convert_to_numpy=True, show_progress_bar=True)
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    print("Saving index...")
    faiss.write_index(index, INDEX_FILE)
    np.save(META_FILE, np.array(chunks, dtype=object))
    print("Done.")

# ----------------------------
# Load Index
# ----------------------------
def load_index():
    index  = faiss.read_index(INDEX_FILE)
    chunks = np.load(META_FILE, allow_pickle=True)
    return index, chunks

# ----------------------------
# Search (same as v1 + BGE query prefix)
# ----------------------------
def search(query, index, chunks, top_k=TOP_K):
    # BGE uses different prefix for queries vs documents
    q_text  = f"Represent this query for retrieval: {query}"
    q_vec   = model.encode([q_text], convert_to_numpy=True)
    faiss.normalize_L2(q_vec)

    distances, indices = index.search(q_vec, top_k)
    results = []
    for score, idx in zip(distances[0], indices[0]):
        results.append((float(score), str(chunks[idx])))
    return results

# ----------------------------
# GPT Answer
# ----------------------------
def generate_answer(question, results):
    context = ""
    for i, (score, text) in enumerate(results):
        context += f"[Passage {i+1}]\n{text}\n\n"

    prompt = f"""You are a document analysis assistant.

Use ONLY the passages below to answer the question.
- Give a direct, detailed, and complete answer.
- For each item (element, claim, feature, step), explain WHAT IT IS and WHAT IT DOES — not just its name or code.
- Do not just list labels or codes like B1.4, B2 etc. — describe them fully in plain language.
- Do not mention scores or passage numbers.
- If not found, say exactly: "Not found in the provided document."

Passages:
{context}

Question: {question}

Answer:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a precise document analyst. When listing elements or features, always describe what each one is and what it does in full detail. Never just list codes or labels without explanation. Answer only from the given context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1
    )
    return response.choices[0].message.content

# ----------------------------
# CLI
# ----------------------------
if __name__ == "__main__":
    if not os.path.exists(INDEX_FILE) or not os.path.exists(META_FILE):
        build_index()

    print("\nRAG CLI Ready. Type your question or 'exit'.\n")
    index, chunks = load_index()

    while True:
        question = input(">> ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit", "bye", "q"):
            break

        results = search(question, index, chunks)
        answer = generate_answer(question, results)
        print(f"\n{answer}\n")