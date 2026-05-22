# ========================================
# FILE 2: preprocessing.py
# QuillMind - Q&A Module (Abantika's Part)
# LOCAL GPU VERSION
# Handles: PDF/DOCX reading, text cleaning,
#          chunking, and FAISS embedding store
# ========================================

import re
import os
import traceback
import nltk

# Auto-download NLTK sentence tokenizer data if missing
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("[NLTK] Downloading 'punkt' tokenizer data for sentence chunking...")
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

# Device Configurations
import numpy as np
import pdfplumber
import PyPDF2
from docx import Document
from sentence_transformers import SentenceTransformer, CrossEncoder
import nltk
from nltk.tokenize import sent_tokenize
import pickle

nltk.download('punkt_tab', quiet=True)

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("[Warning] faiss not found. Run: pip install faiss-gpu  or  pip install faiss-cpu")

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
CHUNK_SIZE    = 400     # words per chunk (larger = more context per query)
CHUNK_OVERLAP = 80      # overlapping words to preserve cross-chunk context
# Using a stronger embedding model — GPU can handle it comfortably
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
# bge-large is significantly better than MiniLM for academic/technical text
RERANKER_MODEL  = "BAAI/bge-reranker-base"
# Cross-encoder reranker: retrieve 15 candidates, rerank to top-k for better precision


# ─────────────────────────────────────────
# STEP 1: DOCUMENT READING
# ─────────────────────────────────────────

def read_pdf(file_path: str) -> str:
    """
    Extract raw text from a PDF.
    pdfplumber handles complex layouts (tables, columns) better.
    Falls back to PyPDF2 for simple PDFs.
    """
    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        if len(text.strip()) > 100:
            print(f"[PDF] Extracted {len(text):,} characters via pdfplumber.")
            return text
    except Exception as e:
        print(f"[PDF] pdfplumber failed: {e} — trying PyPDF2 ...")

    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
        print(f"[PDF] Extracted {len(text):,} characters via PyPDF2.")
    except Exception as e:
        print(f"[PDF] PyPDF2 also failed: {e}")

    return text


def read_docx(file_path: str) -> str:
    """
    Extract text from .docx — reads all paragraphs and table cells.
    """
    doc = Document(file_path)
    parts = []

    # Paragraphs
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    # Tables (important for academic documents)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)

    text = "\n".join(parts)
    print(f"[DOCX] Extracted {len(text):,} characters from {len(parts)} blocks.")
    return text


def read_document(file_path: str) -> str:
    """
    Auto-detect file type and extract text.
    Supports: .pdf, .docx
    """
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == ".pdf":
        return read_pdf(file_path)
    elif ext == ".docx":
        return read_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: '{ext}'. Only .pdf and .docx are supported.")


# ─────────────────────────────────────────
# STEP 2: TEXT CLEANING
# ─────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Remove noise: control chars, excessive whitespace,
    standalone page numbers, and common PDF artifacts.
    """
    # Remove non-printable / control characters (keep newlines)
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    # Remove standalone page numbers
    text = re.sub(r'(?m)^\s*\d+\s*$', '', text)
    text = re.sub(r'\bPage\s+\d+\b', '', text, flags=re.IGNORECASE)
    # Collapse spaces
    text = re.sub(r' {2,}', ' ', text)
    # Collapse blank lines > 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()
    print(f"[Clean] Cleaned text: {len(text):,} characters remaining.")
    return text


# ─────────────────────────────────────────
# STEP 3: CHUNKING
# ─────────────────────────────────────────

def chunk_text(text: str,
               chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list:
    """
    Split text into overlapping word-based windows.
    Overlap preserves context across chunk boundaries —
    critical so answers don't get cut in half.

    Returns:
        List[str] of chunk strings.
    """
    words = text.split()
    chunks, start = [], 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap

    print(f"[Chunk] {len(chunks)} chunks created "
          f"(size={chunk_size} words, overlap={overlap} words).")
    return chunks


def chunk_text_sentences(text: str,
                         chunk_size: int = CHUNK_SIZE,
                         overlap: int = CHUNK_OVERLAP) -> list:
    """
    Sentence-aware chunking — splits at sentence boundaries rather than
    arbitrary word positions. Prevents answers from being cut mid-sentence,
    which significantly improves QA accuracy over word-based splitting.

    Returns:
        List[str] of chunk strings.
    """
    try:
        sentences = sent_tokenize(text)
    except LookupError:
        print("[NLTK] Missing tokenizer data. Downloading 'punkt' and 'punkt_tab'...")
        nltk.download('punkt')
        nltk.download('punkt_tab')
        sentences = sent_tokenize(text)

    chunks, current, current_len = [], [], 0

    for sent in sentences:
        word_count = len(sent.split())
        if current_len + word_count > chunk_size and current:
            chunks.append(" ".join(current))
            # Overlap: carry over last N words worth of sentences
            overlap_sents, overlap_len = [], 0
            for s in reversed(current):
                sw = len(s.split())
                if overlap_len + sw <= overlap:
                    overlap_sents.insert(0, s)
                    overlap_len += sw
                else:
                    break
            current, current_len = overlap_sents, overlap_len

        current.append(sent)
        current_len += word_count

    if current:
        chunks.append(" ".join(current))

    print(f"[Chunk] {len(chunks)} sentence-aware chunks created "
          f"(size≈{chunk_size} words, overlap≈{overlap} words).")
    return chunks


# ─────────────────────────────────────────
# STEP 4: EMBEDDING STORE (FAISS)
# ─────────────────────────────────────────

class EmbeddingStore:
    """
    Encodes text chunks with a sentence-transformer and
    stores them in a FAISS index for fast cosine-similarity search.

    GPU note: sentence-transformers automatically uses CUDA
    if available — encoding 1000 chunks takes ~2s on GPU vs ~30s on CPU.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL,
                 reranker_name: str = RERANKER_MODEL):
        print(f"[Embed] Loading embedding model: {model_name} ...")
        self.model    = SentenceTransformer(model_name)
        self.index    = None
        self.chunks   = []
        print(f"[Embed] Model loaded on device: {self.model.device}")
        print(f"[Embed] Loading cross-encoder reranker: {reranker_name} ...")
        self.reranker = CrossEncoder(reranker_name)
        print(f"[Embed] Reranker ready.")

    def build(self, chunks: list):
        """Encode chunks and build FAISS index."""
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS not installed. Run: pip install faiss-gpu")

        self.chunks = chunks
        print(f"[Embed] Encoding {len(chunks)} chunks ...")
        embeddings = self.model.encode(
            chunks,
            show_progress_bar=True,
            convert_to_numpy=True,
            batch_size=64          # larger batch = faster on GPU
        )

        # L2-normalize for cosine similarity via inner product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-10)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))
        print(f"[Embed] FAISS index: {self.index.ntotal} vectors, dim={dim}.")

    def search(self, query: str, top_k: int = 5, rerank_k: int = 15) -> list:
        """
        Two-stage retrieval for higher accuracy:
          Stage 1 — FAISS cosine similarity → top rerank_k candidates
          Stage 2 — BGE cross-encoder reranker → re-scores and picks top_k

        The cross-encoder reads (query, chunk) together, giving far more
        accurate relevance scoring than embedding similarity alone (+15-25%).

        Returns:
            List of (chunk_text, rerank_score) tuples, sorted by relevance.
        """
        q_emb = self.model.encode([query], convert_to_numpy=True)
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-10)

        k = min(rerank_k, self.index.ntotal)
        scores, indices = self.index.search(q_emb.astype(np.float32), k)
        candidates = [
            (self.chunks[idx], float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx < len(self.chunks)
        ]

        # Cross-encoder reranking: reads (query, chunk) pairs together
        pairs = [[query, chunk] for chunk, _ in candidates]
        rerank_scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(candidates, rerank_scores),
            key=lambda x: x[1], reverse=True
        )
        results = [(chunk, float(rs)) for (chunk, _), rs in ranked[:top_k]]
        print(f"[Search] Reranked top-{top_k} from {k} candidates. "
              f"Best rerank score: {results[0][1]:.4f}")
        return results

    def save(self, path: str = "qa_store"):
        faiss.write_index(self.index, f"{path}.index")
        with open(f"{path}.chunks", "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[Save] Store saved → {path}.index / {path}.chunks")

    def load(self, path: str = "qa_store"):
        self.index  = faiss.read_index(f"{path}.index")
        with open(f"{path}.chunks", "rb") as f:
            self.chunks = pickle.load(f)
        print(f"[Load] {len(self.chunks)} chunks, {self.index.ntotal} vectors loaded.")


# ─────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────

def process_document(file_path: str) -> EmbeddingStore:
    """
    Read → Clean → Chunk → Embed in one call.

    Usage:
        store = process_document("lecture_notes.pdf")
        hits  = store.search("What is backpropagation?", top_k=3)
    """
    print("\n" + "="*55)
    print(f"  Processing: {os.path.basename(file_path)}")
    print("="*55)

    raw   = read_document(file_path)
    clean = clean_text(raw)
    chunks = chunk_text_sentences(clean)   # sentence-aware for better QA accuracy

    store = EmbeddingStore()
    store.build(chunks)

    print("\n[Pipeline] ✅ Document ready for Q&A.\n")
    return store


# ─────────────────────────────────────────
# DATASET NOTE
# ─────────────────────────────────────────
"""
DATASET: SQuAD 2.0  (Stanford Question Answering Dataset v2)
──────────────────────────────────────────────────────────────
• 150,000+ QA pairs on real Wikipedia passages
• Includes ~50k UNANSWERABLE questions → teaches models to abstain
  rather than hallucinate
• Free via HuggingFace:
      from datasets import load_dataset
      squad = load_dataset("squad_v2")

PRE-TRAINED CHECKPOINTS USED (already fine-tuned on SQuAD 2.0):
  BERT  → deepset/bert-large-uncased-whole-word-masking-finetuned-squad
  T5    → mrm8488/t5-base-finetuned-squad-v1
  Qwen  → Qwen/Qwen2.5-7B-Instruct  (instruction-tuned, no further fine-tuning needed)
"""


# ─────────────────────────────────────────
# QUICK SELF-TEST
# ─────────────────────────────────────────
if __name__ == "__main__":
    sample = (
        "Deep learning is a subset of machine learning that uses neural networks "
        "with many layers to learn representations from data. Gradient descent is "
        "the optimization algorithm used to minimize the loss function by iteratively "
        "updating the model weights. Backpropagation computes the gradient of the "
        "loss with respect to each weight using the chain rule of calculus."
    )
    clean  = clean_text(sample)
    chunks = chunk_text(clean, chunk_size=30, overlap=5)
    store  = EmbeddingStore()
    store.build(chunks)
    hits = store.search("How does gradient descent work?", top_k=2)
    for i, (chunk, score) in enumerate(hits, 1):
        print(f"\n[Hit {i}] Score={score:.4f}\n  {chunk}")
