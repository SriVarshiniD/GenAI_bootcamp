"""
=============================================================
  Mini Project 2 — Chunk Size Experiment
  Goal: See how chunk size affects answer quality
=============================================================
  Run:
    python experiment.py --pdf sample_document.pdf
=============================================================
"""

import argparse
import fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL   = "google/flan-t5-base"
TOP_K       = 3

# Test questions — same questions asked for every chunk size
TEST_QUESTIONS = [
    "What is RAG?",
    "What is chunking and why does it matter?",
    "What are vector databases used for?",
]

# ── Load PDF ──────────────────────────────────────────────
def load_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append({"text": text, "page": page_num + 1})
    return pages

# ── Chunk with given size and overlap ────────────────────
def make_chunks(pages, chunk_size, overlap):
    chunks = []
    for page_data in pages:
        text = page_data["text"]
        page_num = page_data["page"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page_num,
                    "chunk_id": len(chunks)
                })
            start += chunk_size - overlap
    return chunks

# ── Build ChromaDB collection ─────────────────────────────
def build_store(chunks, model, collection_name):
    client = chromadb.Client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(collection_name)
    texts      = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False)
    collection.add(
        documents  = texts,
        embeddings = embeddings.tolist(),
        ids        = [str(c["chunk_id"]) for c in chunks],
        metadatas  = [{"page": c["page"]} for c in chunks]
    )
    return collection

# ── Retrieve + Generate ───────────────────────────────────
def ask(question, model, collection, llm):
    q_emb    = model.encode([question]).tolist()
    results  = collection.query(query_embeddings=q_emb, n_results=TOP_K)
    context  = "\n---\n".join(results["documents"][0])
    prompt   = (
        f"Answer based ONLY on the context below.\n\n"
        f"Context:\n{context[:1800]}\n\n"
        f"Question: {question}\nAnswer:"
    )
    out = llm(prompt, max_new_tokens=150, do_sample=False)
    return out[0]["generated_text"]

# ── Run experiment for one chunk size ────────────────────
def run_experiment(pages, chunk_size, overlap, model, llm, questions):
    chunks     = make_chunks(pages, chunk_size, overlap)
    collection = build_store(chunks, model, f"exp_{chunk_size}")
    print(f"\n  📦 Chunk size={chunk_size} | Overlap={overlap} | Total chunks={len(chunks)}")

    results = {}
    for q in questions:
        answer = ask(q, model, collection, llm)
        results[q] = answer
    return results

# ── Pretty print comparison table ────────────────────────
def print_comparison(all_results, chunk_sizes, questions):
    print("\n")
    print("=" * 80)
    print("  📊  RESULTS COMPARISON TABLE")
    print("=" * 80)

    for q in questions:
        print(f"\n❓ Question: {q}")
        print("-" * 80)
        for size in chunk_sizes:
            answer = all_results[size][q]
            # Truncate long answers for display
            short = answer[:200] + "..." if len(answer) > 200 else answer
            print(f"  [{size} chars]  {short}")
        print()

    print("=" * 80)
    print("\n📝 OBSERVATION WORKSHEET (fill this in class!)")
    print("-" * 80)
    for q in questions:
        print(f"\nQ: {q}")
        print(f"  Best chunk size for this question : ________")
        print(f"  Why?                              : ________")
    print("\n  Overall best chunk size : ________")
    print("  Reason                  : ________")
    print("=" * 80)

# ── Main ──────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to your PDF")
    args = parser.parse_args()

    # Chunk sizes and their overlaps to test
    experiments = [
        {"chunk_size": 300,  "overlap": 50},
        {"chunk_size": 500,  "overlap": 100},
        {"chunk_size": 1000, "overlap": 150},
    ]

    print("=" * 60)
    print("  🔬 Mini Project 2 — Chunk Size Experiment")
    print("=" * 60)
    print(f"\n📄 Loading PDF: {args.pdf}")
    pages = load_pdf(args.pdf)
    print(f"   ✅ {len(pages)} pages loaded")

    print(f"\n🔢 Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)
    print(f"   ✅ Embedding model ready")

    print(f"\n🤖 Loading LLM (first time takes ~1 min)...")
    llm = pipeline("text-generation", model=LLM_MODEL)
    print(f"   ✅ LLM ready")

    print(f"\n🧪 Running experiments for chunk sizes: 300, 500, 1000...")
    print(f"   Test questions:")
    for i, q in enumerate(TEST_QUESTIONS):
        print(f"   {i+1}. {q}")

    all_results = {}
    for exp in experiments:
        size    = exp["chunk_size"]
        overlap = exp["overlap"]
        results = run_experiment(pages, size, overlap, model, llm, TEST_QUESTIONS)
        all_results[size] = results
        print(f"   ✅ Done for chunk size {size}")

    # Print comparison
    print_comparison(all_results, [e["chunk_size"] for e in experiments], TEST_QUESTIONS)

    # Ask student's own question
    print("\n💬 Now try YOUR OWN question across all chunk sizes!")
    while True:
        q = input("\n❓ Enter your question (or 'quit' to exit): ").strip()
        if q.lower() in ("quit", "exit", "q", ""):
            break
        print("\n⏳ Running across all chunk sizes...")
        for exp in experiments:
            size    = exp["chunk_size"]
            overlap = exp["overlap"]
            chunks  = make_chunks(pages, size, overlap)
            col     = build_store(chunks, model, f"custom_{size}")
            ans     = ask(q, model, col, llm)
            short   = ans[:200] + "..." if len(ans) > 200 else ans
            print(f"\n  [{size} chars]  {short}")

if __name__ == "__main__":
    main()
