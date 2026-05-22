# ========================================
# FILE 3: qa_ensemble.py
# QuillMind - Q&A Module (Abantika's Part)
# LOCAL GPU VERSION
# Ensemble: BERT-large + Flan-T5-large + Qwen2.5-3B-Instruct
# Strategy: Stacking Ensemble + Confidence Scoring
# Dataset:  SQuAD 2.0 (pre-trained checkpoints)
# ========================================

import re
import torch
import numpy as np
from transformers import (
    pipeline,
    T5ForConditionalGeneration,
    T5Tokenizer,
    AutoTokenizer,
    AutoModelForCausalLM,
)

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────

# GPU-grade models — much stronger than the Colab versions
BERT_MODEL = "deepset/bert-large-uncased-whole-word-masking-squad2"
# BERT-large fine-tuned on SQuAD — top extractive QA model, ~340M params

T5_MODEL = "google/flan-t5-large"
# Flan-T5-large (770M params) — instruction-tuned, 3× stronger than T5-base
# Better instruction-following for QA than the original SQuAD fine-tuned T5

QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
# Qwen2.5-3B — fits comfortably in 6 GB VRAM (float16)
# Still significantly stronger than BERT/T5 for generative answers
# (7B requires ~14 GB which exceeds RTX 4050's 6 GB limit)

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
MAX_CONTEXT = 512       # token limit per model call
MIN_WEIGHT  = 0.10      # minimum weighted score to accept an answer

print(f"[Config] Running on: {DEVICE.upper()}")
if DEVICE == "cuda":
    print(f"[Config] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[Config] VRAM available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ─────────────────────────────────────────
# MODEL LOADERS
# ─────────────────────────────────────────

def load_bert():
    """
    BERT-large QA pipeline (extractive).
    Fine-tuned on SQuAD — extracts the exact answer span from context.
    Runs fast on GPU even at large size.
    """
    print(f"\n[BERT] Loading {BERT_MODEL} ...")
    qa_pipe = pipeline(
        "question-answering",
        model=BERT_MODEL,
        tokenizer=BERT_MODEL,
        device=0 if DEVICE == "cuda" else -1,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
    )
    print("[BERT] ✅ Ready.")
    return qa_pipe


def load_t5():
    """
    Flan-T5-large generative QA (770M params, instruction-tuned).
    Stronger than the original SQuAD fine-tuned T5-base — better at following
    natural language instructions for answering questions from context.
    """
    print(f"\n[T5] Loading {T5_MODEL} ...")
    tokenizer = T5Tokenizer.from_pretrained(T5_MODEL)
    model     = T5ForConditionalGeneration.from_pretrained(
        T5_MODEL,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
    )
    model.to(DEVICE).eval()
    print("[T5] ✅ Ready.")
    return tokenizer, model


def load_qwen():
    """
    Qwen2.5-3B-Instruct — instruction-tuned LLM, fits in 6 GB VRAM (float16).
    Best open-source answer generator that runs on RTX 4050.
    Rivals GPT-3.5 quality for constrained document QA.
    """
    print(f"\n[Qwen] Loading {QWEN_MODEL} (this may take 1-2 minutes first time) ...")
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
    model     = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL,
        torch_dtype=torch.float16,          # float16 cuts VRAM usage in half
        device_map="auto",                  # auto-distributes across GPUs if multiple
        trust_remote_code=True
    )
    model.eval()
    print("[Qwen] ✅ Ready.")
    return tokenizer, model


# ─────────────────────────────────────────
# PER-MODEL ANSWER FUNCTIONS
# ─────────────────────────────────────────

def bert_answer(pipe, question: str, context: str) -> dict:
    """
    BERT extractive answer — best for factual, short answers.
    Returns the answer span + confidence score directly from SQuAD head.
    """
    try:
        ctx = " ".join(context.split()[:450])   # stay within BERT's 512-token window
        out = pipe(question=question, context=ctx)
        ans   = out.get("answer", "").strip()
        score = float(out.get("score", 0.0))

        if not ans or ans.lower() in ["", "[cls]", "[sep]"]:
            return {"answer": "", "score": 0.0}

        print(f"  [BERT] '{ans[:80]}' | conf={score:.4f}")
        return {"answer": ans, "score": score}

    except Exception as e:
        print(f"  [BERT] Error: {e}")
        return {"answer": "", "score": 0.0}


def t5_answer(tokenizer, model, question: str, context: str) -> dict:
    """
    T5 generative answer — best for paraphrased, complete-sentence answers.
    Beam search (num_beams=5) gives more coherent output than greedy.
    """
    try:
        input_text = (
            f"Answer the question based on the context below.\n"
            f"Context: {context}\n"
            f"Question: {question}\n"
            f"Answer:"
        )
        tokens = tokenizer(
            input_text,
            return_tensors="pt",
            max_length=MAX_CONTEXT,
            truncation=True,
            padding=True
        ).to(DEVICE)

        with torch.no_grad():
            out = model.generate(
                **tokens,
                max_new_tokens=120,
                num_beams=5,
                early_stopping=True,
                output_scores=True,
                return_dict_in_generate=True
            )

        ans = tokenizer.decode(out.sequences[0], skip_special_tokens=True).strip()

        # Convert beam score to a 0-1 probability
        if hasattr(out, "sequences_scores") and out.sequences_scores is not None:
            score = min(float(torch.exp(out.sequences_scores[0]).item()), 1.0)
        else:
            score = 0.5

        print(f"  [T5]   '{ans[:80]}' | conf={score:.4f}")
        return {"answer": ans, "score": score}

    except Exception as e:
        print(f"  [T5] Error: {e}")
        return {"answer": "", "score": 0.0}


def qwen_answer(tokenizer, model, question: str, context: str) -> dict:
    """
    Qwen2.5-7B generative answer — most fluent, reasoning-capable.
    Uses chat template with a system prompt constraining it to the context.
    Produces the most human-readable answers of the three models.
    """
    try:
        ctx = " ".join(context.split()[:400])

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an accurate academic Q&A assistant. "
                    "Answer ONLY based on the provided context. "
                    "Be concise (2-4 sentences). "
                    "If the answer is not in the context, say: "
                    "'The document does not contain enough information to answer this.'"
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{ctx}\n\nQuestion: {question}"
            }
        ]

        text   = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,            # deterministic — better for factual answers
                temperature=1.0,
                repetition_penalty=1.1,     # prevents repetitive output
                pad_token_id=tokenizer.eos_token_id
            )

        # Decode only newly generated tokens (skip the prompt)
        new_tokens = out[0][inputs.input_ids.shape[1]:]
        ans = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        # Dynamic confidence: grounding in context is a proxy for answer quality
        # Better than hardcoding 0.75 — prevents wrong Qwen answers from always winning
        grounding = jaccard_overlap(ans, ctx)
        score = round(min(0.55 + grounding * 0.45, 1.0), 4)
        print(f"  [Qwen] '{ans[:80]}' | conf={score:.4f}")
        return {"answer": ans, "score": score}

    except Exception as e:
        print(f"  [Qwen] Error: {e}")
        return {"answer": "", "score": 0.0}


# ─────────────────────────────────────────
# CONFIDENCE SCORING UTILITIES
# ─────────────────────────────────────────

def jaccard_overlap(a: str, b: str) -> float:
    """
    Jaccard word-overlap between answer and context.
    Measures how grounded the answer is in the source passage.
    """
    wa = set(re.sub(r'[^\w\s]', '', a.lower()).split())
    wb = set(re.sub(r'[^\w\s]', '', b.lower()).split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def refine_grammar(text: str) -> str:
    """
    Light post-processing: capitalise, punctuate, remove artefacts.
    For deeper correction install language-tool-python and swap this in.
    """
    if not text:
        return text
    text = text[0].upper() + text[1:]
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\s+([,\.!?])', r'\1', text)
    if text[-1] not in ".!?":
        text += "."
    return text.strip()


# ─────────────────────────────────────────
# STACKING ENSEMBLE FUSION
# ─────────────────────────────────────────

def ensemble_fusion(results: list, context: str) -> dict:
    """
    Stacking Ensemble with weighted confidence scoring.

    Score formula (per answer):
        weighted = model_confidence × 0.60
                 + jaccard_overlap(answer, context) × 0.25
                 + length_bonus × 0.15
                 + model_bias (BERT=0.0, T5=0.02, Qwen=0.05)

    length_bonus: rewards answers that are informative (not too short,
    not too long) — penalises 1-word extractions and run-on paragraphs.

    Args:
        results : list of {'model', 'answer', 'score'}
        context : the retrieved passage used for all models

    Returns:
        dict with 'final_answer', 'chosen_model', 'all_results'
    """
    print("\n[Ensemble] Scoring ...")

    scored = []
    for r in results:
        ans = r.get("answer", "").strip()
        if not ans:
            continue

        conf      = r["score"]
        jaccard   = jaccard_overlap(ans, context)

        # Length bonus: optimal answer = 10-60 words
        words = len(ans.split())
        if words < 3:
            length_bonus = 0.0
        elif words <= 60:
            length_bonus = min(words / 60, 1.0)
        else:
            length_bonus = max(0.0, 1.0 - (words - 60) / 100)

        # Model bias: Qwen is instruction-tuned and strongest for generative QA
        model_bias = {"BERT": 0.0, "T5": 0.02, "Qwen": 0.05}.get(r["model"], 0.0)
        weighted = (conf * 0.60 + jaccard * 0.25
                    + length_bonus * 0.15 + model_bias)

        print(f"  [{r['model']:4s}] conf={conf:.3f} | "
              f"jaccard={jaccard:.3f} | len_bonus={length_bonus:.3f} | "
              f"bias={model_bias:.2f} | weighted={weighted:.3f}")

        scored.append({**r, "jaccard": jaccard,
                       "length_bonus": length_bonus,
                       "model_bias": model_bias,
                       "weighted_score": weighted})

    if not scored:
        return {
            "final_answer": "I could not find a relevant answer in the uploaded document.",
            "chosen_model": "None",
            "all_results":  results
        }

    scored.sort(key=lambda x: x["weighted_score"], reverse=True)
    best = scored[0]

    if best["weighted_score"] < MIN_WEIGHT:
        return {
            "final_answer": "The document does not appear to contain enough information to answer this question.",
            "chosen_model": "Fallback",
            "all_results":  scored
        }

    final = refine_grammar(best["answer"])
    print(f"\n[Ensemble] ✅ Winner: {best['model']} "
          f"(weighted={best['weighted_score']:.3f})\n"
          f"[Ensemble] Final answer: {final[:120]}")

    return {
        "final_answer":  final,
        "chosen_model":  best["model"],
        "all_results":   scored
    }


# ─────────────────────────────────────────
# MAIN ENSEMBLE CLASS
# ─────────────────────────────────────────

class QAEnsemble:
    """
    Full Q&A ensemble for local GPU (RTX 4050, 6 GB VRAM):
        BERT-large      (extractive, SQuAD 2.0 fine-tuned)
      + Flan-T5-large   (generative, instruction-tuned, 770M params)
      + Qwen2.5-3B      (instruction LLM, fits in 6 GB VRAM)

    Usage:
        qa = QAEnsemble()
        qa.load_models()
        result = qa.answer("What is photosynthesis?", context="...")
        print(result["final_answer"])
    """

    def __init__(self):
        self.bert_pipe = None
        self.t5_tok    = None
        self.t5_model  = None
        self.q_tok     = None
        self.q_model   = None
        self.ready     = False

    def load_models(self):
        """Download and load all three models. Call once at startup."""
        print("\n" + "="*55)
        print("  Loading Q&A Ensemble (GPU)")
        print("="*55)
        self.bert_pipe            = load_bert()
        self.t5_tok, self.t5_model = load_t5()
        self.q_tok, self.q_model   = load_qwen()
        self.ready = True
        print("\n[Ensemble] ✅ All models loaded.\n")

    def answer(self, question: str, context: str) -> dict:
        """
        Run all three models and return the best fused answer.

        Args:
            question : user's question string
            context  : retrieved passage from the document

        Returns:
            dict:
              'final_answer' — refined best answer (str)
              'chosen_model' — which model won (str)
              'all_results'  — per-model scores (list)
        """
        if not self.ready:
            raise RuntimeError("Call load_models() first.")

        print(f"\n{'='*55}")
        print(f"Q: {question}")
        print(f"Context preview: {context[:100]} ...")
        print("="*55)

        b = bert_answer(self.bert_pipe, question, context)
        t = t5_answer(self.t5_tok, self.t5_model, question, context)
        q = qwen_answer(self.q_tok, self.q_model, question, context)

        all_results = [
            {"model": "BERT", **b},
            {"model": "T5",   **t},
            {"model": "Qwen", **q},
        ]

        return ensemble_fusion(all_results, context)

    def answer_from_store(self, question: str, store,
                          top_k: int = 5) -> dict:
        """
        Recommended entry point: retrieves top-k chunks from an EmbeddingStore,
        merges them as a single context, and answers.

        Passing merged multi-chunk context gives models broader document
        coverage — especially important for multi-part questions where
        the answer spans multiple passages.

        Args:
            question : user's question string
            store    : EmbeddingStore instance (from preprocessing.py)
            top_k    : number of top chunks to merge as context (default 5)

        Returns:
            Same dict as answer() — 'final_answer', 'chosen_model', 'all_results'
        """
        hits = store.search(question, top_k=top_k)
        merged_context = " ".join(chunk for chunk, score in hits)
        return self.answer(question, merged_context)


# ─────────────────────────────────────────
# QUICK FUSION TEST (no model download)
# ─────────────────────────────────────────
if __name__ == "__main__":
    dummy = [
        {"model": "BERT", "answer": "gradient descent minimizes the loss function", "score": 0.88},
        {"model": "T5",   "answer": "Gradient descent is an optimization algorithm that updates weights.", "score": 0.62},
        {"model": "Qwen", "answer": "Gradient descent works by computing the gradient of the loss and stepping in the opposite direction to reduce error.", "score": 0.75},
    ]
    ctx = (
        "Gradient descent is the core optimization algorithm used to train neural networks. "
        "It minimizes the loss function by computing gradients and updating the model weights "
        "iteratively in the direction that reduces the error."
    )
    result = ensemble_fusion(dummy, ctx)
    print("\n=== RESULT ===")
    print(f"Answer : {result['final_answer']}")
    print(f"Winner : {result['chosen_model']}")
