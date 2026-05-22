# ========================================
# FILE 4: app.py
# QuillMind - Q&A Module (Abantika's Part)
# LOCAL GPU VERSION — Gradio UI
# Run: python app.py
# Opens at: http://localhost:7860
# ========================================

"""
HOW TO RUN (local machine):
────────────────────────────
1.  Open terminal in the project folder
2.  Install dependencies:
        pip install torch --index-url https://download.pytorch.org/whl/cu124
        pip install -r requirements.txt
        pip install faiss-gpu          # or faiss-cpu as fallback

3.  Start the app:
        python app.py

4.  Open browser at:  http://localhost:7860

FIRST RUN NOTE:
    HuggingFace will download model weights automatically:
    • BERT-large   ~1.3 GB
    • Flan-T5-large ~3.0 GB
    • Qwen2.5-3B   ~6.0 GB  (downloaded once, cached in ~/.cache/huggingface)
    Total: ~10.5 GB of disk space needed.
    After first run, startup is fast (loaded from cache).
"""

import os
import traceback
import gradio as gr
import gradio_client.utils as client_utils

# --- Monkey-Patch Gradio 4 Schema Bug ---
original_get_type = client_utils.get_type
def patched_get_type(schema):
    if isinstance(schema, bool):
        return "boolean"
    return original_get_type(schema)
client_utils.get_type = patched_get_type
# ----------------------------------------

from preprocessing import process_document, EmbeddingStore
from qa_ensemble   import QAEnsemble

# ─────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────
_store:    EmbeddingStore = None
_qa:       QAEnsemble     = None
_doc_name: str            = ""


# ─────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────

def initialize():
    """Load all models once before the UI opens."""
    global _qa
    print("\n" + "="*55)
    print("  QuillMind Q&A Module — Starting (Local GPU)")
    print("="*55)
    _qa = QAEnsemble()
    _qa.load_models()
    print("\n[App] ✅ Models ready. Launching UI ...\n")


# ─────────────────────────────────────────
# DOCUMENT UPLOAD HANDLER
# ─────────────────────────────────────────

def upload_document(file) -> str:
    """
    Process the uploaded PDF or DOCX and build the FAISS index.
    Returns a status string shown in the UI.
    """
    global _store, _doc_name

    if file is None:
        return "⚠️ No file selected. Please upload a PDF or DOCX."

    try:
        file_path  = file.name
        _doc_name  = os.path.basename(file_path)
        _store     = process_document(file_path)

        return (
            f"✅ **Document loaded:** {_doc_name}\n"
            f"📄 **{len(_store.chunks)} chunks** indexed in FAISS.\n\n"
            f"You can now ask questions about this document."
        )

    except Exception as e:
        traceback.print_exc()
        return f"❌ Error processing document:\n```\n{str(e)}\n```"


# ─────────────────────────────────────────
# Q&A HANDLER
# ─────────────────────────────────────────

def answer_question(question: str, top_k: int) -> tuple:
    """
    Retrieve relevant chunks → run ensemble → return answer + details.

    Returns:
        (answer_markdown, details_markdown)
    """
    global _store, _qa, _doc_name

    if _store is None:
        return "⚠️ Please upload a document first.", ""

    question = question.strip()
    if not question:
        return "⚠️ Please enter a question.", ""

    try:
        # 1. Semantic retrieval
        hits = _store.search(question, top_k=top_k)
        if not hits:
            return "❌ No relevant passages found in the document.", ""

        # 2 & 3. Combine chunks and run ensemble Q&A
        # We use the new answer_from_store which merges the top-k chunks automatically
        result = _qa.answer_from_store(question=question, store=_store, top_k=top_k)

        final_answer  = result["final_answer"]
        chosen_model  = result["chosen_model"]
        all_results   = result["all_results"]

        # ── Answer panel ──────────────────────────────────
        answer_md = f"### 💬 Answer\n\n{final_answer}"

        # ── Details panel ─────────────────────────────────
        lines = [f"**🏆 Winning model:** `{chosen_model}`\n"]
        lines.append("| Model | Confidence | Jaccard | Length | Weighted |")
        lines.append("|-------|-----------|---------|--------|----------|")
        for r in all_results:
            lines.append(
                f"| **{r.get('model','?')}** "
                f"| {r.get('score', 0):.3f} "
                f"| {r.get('jaccard', 0):.3f} "
                f"| {r.get('length_bonus', 0):.3f} "
                f"| {r.get('weighted_score', 0):.3f} |"
            )

        lines.append("\n**Individual model answers:**")
        for r in all_results:
            ans_preview = r.get("answer", "_(no answer)_")[:200]
            lines.append(f"\n**{r.get('model')}:** {ans_preview}")

        lines.append(f"\n---\n**📄 Top retrieved passage** *(from {_doc_name})*:")
        if hits:
            lines.append(f"> {hits[0][0][:400]} ...")

        details_md = "\n".join(lines)

        return answer_md, details_md

    except Exception as e:
        traceback.print_exc()
        return f"❌ Error during Q&A:\n```\n{str(e)}\n```", ""


# ─────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="QuillMind — Q&A Module",
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css="""
            #header { text-align: center; }
            .answer-box { font-size: 1.05em; line-height: 1.6; }
        """
    ) as demo:

        gr.Markdown("""
        # 📚 QuillMind — Q&A Module
        **Abantika Guin | Final Year Project | CSE (AI & ML) | SKFGI**

        Upload your study material and ask questions.
        Answers are generated by an **ensemble of BERT-large + Flan-T5-large + Qwen2.5-3B**
        with confidence-weighted stacking fusion.
        """, elem_id="header")

        # ── Row 1: Upload + Settings ──────────────────────
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                gr.Markdown("### 📁 Step 1 — Upload Document")
                file_input = gr.File(
                    label="PDF or DOCX",
                    file_types=[".pdf", ".docx"],
                    type="filepath"
                )
                upload_btn    = gr.Button("⚙️ Process Document", variant="primary", size="lg")
                upload_status = gr.Markdown("_No document loaded._")

                gr.Markdown("---\n### ⚙️ Retrieval Settings")
                top_k_slider = gr.Slider(
                    minimum=1, maximum=6, value=3, step=1,
                    label="Top-K chunks to retrieve",
                    info="More chunks = wider context, slightly slower"
                )
                gr.Markdown(
                    "**Embedding model:** `BAAI/bge-large-en-v1.5`\n\n"
                    "**Vector store:** FAISS (GPU-accelerated)"
                )

            # ── Row 1 Right: Q&A ──────────────────────────
            with gr.Column(scale=2):
                gr.Markdown("### ❓ Step 2 — Ask a Question")
                question_input = gr.Textbox(
                    label="Your question",
                    placeholder="e.g.  What is backpropagation?",
                    lines=3
                )
                ask_btn = gr.Button("🔍 Get Answer", variant="primary", size="lg")

                answer_output = gr.Markdown(
                    value="_Answer appears here..._",
                    elem_classes=["answer-box"]
                )

                with gr.Accordion("📊 Model Breakdown & Retrieved Passage", open=False):
                    details_output = gr.Markdown(
                        value="_Details appear after answering._"
                    )

        # ── Examples ─────────────────────────────────────
        gr.Markdown("---\n### 💡 Example Questions")
        gr.Examples(
            examples=[
                ["What is the main topic of this document?"],
                ["Explain the key methods described."],
                ["What are the conclusions or findings?"],
                ["What datasets or tools are mentioned?"],
                ["Summarise the introduction in simple terms."],
            ],
            inputs=question_input
        )

        # ── Footer ───────────────────────────────────────
        gr.Markdown("""
        ---
        | Model | Type | Fine-tuned on | Role in Ensemble |
        |-------|------|--------------|-----------------|
        | `deepset/bert-large-uncased-whole-word-masking-squad2` | Extractive | SQuAD 2.0 | Span extraction |
        | `google/flan-t5-large` | Generative | Instruction-Tuned | Answer reformulation |
        | `Qwen/Qwen2.5-3B-Instruct` | Instruction LLM | General + RLHF | Fluent generation |

        **Fusion:** weighted score = `conf × 0.60 + jaccard × 0.25 + length_bonus × 0.15 + model_bias`
        """)

        # ── Event Wiring ──────────────────────────────────
        upload_btn.click(upload_document, inputs=[file_input], outputs=[upload_status])
        ask_btn.click(answer_question, inputs=[question_input, top_k_slider],
                      outputs=[answer_output, details_output])
        question_input.submit(answer_question, inputs=[question_input, top_k_slider],
                              outputs=[answer_output, details_output])

    return demo


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

if __name__ == "__main__":
    initialize()            # load all models

    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1", # changed from 0.0.0.0 to fix Windows localhost error
        server_port=7860,
        share=False,             # no public tunnel — local machine only
        inbrowser=True,          # auto-open browser tab
        show_error=True
    )
