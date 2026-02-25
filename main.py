"""
Mini Project — Chat with a PDF (Stable RAG Version)
Runs 100% on CPU
"""

import argparse
import fitz
import chromadb
from chromadb.utils import embedding_functions
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re


# ── Config ─────────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL   = "google/flan-t5-base"
DB_PATH     = "./rag_db"
COLLECTION  = "advanced_rag_docs"
TOP_K       =  3  # reduced for small model


# ── Step 1: Extract Text ───────────────────────────────
def extract_text(pdf_path):
    print(f"\n📄 Reading {pdf_path}")
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text


# ── Step 2: Sentence-aware Chunking ─────────────────────
def sentence_chunk(text, chunk_size=800):
    print("\n✂️ Creating sentence-aware chunks (regex)...")

    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current_chunk = ""

    for sent in sentences:
        if len(current_chunk) + len(sent) <= chunk_size:
            current_chunk += " " + sent
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sent

    if current_chunk:
        chunks.append(current_chunk.strip())

    print(f"   ✅ Created {len(chunks)} chunks")
    return chunks


# ── Step 3: Build Persistent Vector Store ──────────────
def build_store(chunks):
    print("\n🔢 Initializing Embeddings...")

    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )

    client = chromadb.PersistentClient(path=DB_PATH)

    try:
        client.delete_collection(COLLECTION)
    except:
        pass

    collection = client.create_collection(
        name=COLLECTION,
        embedding_function=embed_fn
    )

    print("💾 Storing chunks...")
    collection.add(
        documents=chunks,
        ids=[str(i) for i in range(len(chunks))]
    )

    print("   ✅ Vector store saved to disk")
    return collection


# ── Step 4: Retrieve Context ────────────────────────────
def retrieve_context(collection, query):
    results = collection.query(
        query_texts=[query],
        n_results=TOP_K
    )

    docs = results["documents"][0]
    distances = results["distances"][0]

    context = []
    for doc, dist in zip(docs, distances):
        context.append((doc, 1 - dist))

    return context


# ── Step 5: Generate Answer ─────────────────────────────
def generate(query, context_chunks, tokenizer, model):

    context_text = ""
    for chunk, _ in context_chunks:
        if len(context_text) + len(chunk) < 1200:
            context_text += chunk + "\n\n"
        else:
            break

    prompt = f"""
Answer the question using only the context below.
If the answer is not present, say: Not found in document.

Context:
{context_text}

Question:
{query}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=120
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return answer.strip()


# ── Main ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    args = parser.parse_args()

    print("=" * 60)
    print("🤖 Stable RAG — Sentence Chunking + Persistent DB")
    print("=" * 60)

    # Build index
    text = extract_text(args.pdf)
    chunks = sentence_chunk(text)
    collection = build_store(chunks)

    # Load LLM
    print("\n🤖 Loading LLM...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
    print("   ✅ Ready!")

    # Interactive loop
    while True:
        query = input("\n❓ Ask a question (type 'quit'): ").strip()

        if query.lower() in ["quit", "exit"]:
            print("👋 Goodbye!")
            break

        context_chunks = retrieve_context(collection, query)

        print("\n📎 Retrieved Chunks:")
        for i, (_, score) in enumerate(context_chunks):
            print(f"[{i+1}] Similarity: {score:.2f}")

        print("\n⏳ Generating answer...")
        answer = generate(query, context_chunks, tokenizer, model)

        print("\n" + "=" * 60)
        print(answer)
        print("=" * 60)


if __name__ == "__main__":
    main()