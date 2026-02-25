# 🔬 Mini Project 2 — Chunk Size Experiment

See exactly how chunk size changes your RAG answers!

---

## 📁 Folder Structure

```
chunk_experiment/
├── experiment.py          ← main script
├── requirements.txt       ← dependencies (same as Project 1)
├── README.md              ← this file
└── sample_document.pdf    ← COPY THIS FROM PROJECT 1 FOLDER
```

> ⚠️ Copy `sample_document.pdf` from Project 1 into this folder!

---

## ▶️ How to Run

```powershell
python experiment.py --pdf sample_document.pdf
```

---

## 💬 What You Will See

The script automatically:
1. Runs RAG **3 times** — chunk sizes 300, 500, and 1000
2. Asks the **same 3 questions** each time
3. Prints a **side-by-side comparison table**
4. Shows an **observation worksheet** for you to fill in
5. Lets you ask **your own questions** across all sizes

---

## 📊 Example Output

```
===========================================================================
  📊  RESULTS COMPARISON TABLE
===========================================================================

❓ Question: What is RAG?
---------------------------------------------------------------------------
  [300 chars]  RAG stands for retrieval augmented...  (incomplete)
  [500 chars]  Retrieval Augmented Generation is a technique that combines
               information retrieval with language generation...
  [1000 chars] Retrieval Augmented Generation, or RAG, is a technique...
               it solves hallucination and private data problems...

❓ Question: What is chunking and why does it matter?
---------------------------------------------------------------------------
  [300 chars]  Chunking is splitting text...
  [500 chars]  Chunking is the process of splitting a large document into
               smaller pieces. Chunk size significantly affects quality...
  [1000 chars] Chunking is splitting documents. If chunks too small, context
               lost. If too large, too much irrelevant info is retrieved...
```

---

## 📝 Observation Worksheet

After running, fill this in:

| Question | Best Chunk Size | Why? |
|----------|----------------|------|
| What is RAG? | | |
| What is chunking? | | |
| What are vector databases for? | | |
| **Overall best** | | |

---

## 🧠 Key Concept Reminder

| Chunk Size | Problem | Effect on Answer |
|------------|---------|-----------------|
| Too small (300) | Loses context | Answer is incomplete |
| Just right (500) | Good balance | Answer is accurate |
| Too large (1000) | Too much noise | Answer has extra irrelevant info |

Overlap = shared text between chunks so no sentence is cut in half.
