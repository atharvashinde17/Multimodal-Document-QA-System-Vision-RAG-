"""Web interface (Gradio). Runs locally:

    python app.py        then open http://127.0.0.1:7860
"""
from pathlib import Path

import gradio as gr

from vision_rag import config, qa
from vision_rag.ingest import ingest
from vision_rag.library import Library

LIB = Library()
INTENT_LABEL = {"FACTUAL": "🔎 Fact lookup", "MATH": "🧮 Calculation", "SUMMARY": "📝 Summary"}


def doc_names() -> list[str]:
    return [d.name for d in LIB.documents()]


def library_table() -> list[list]:
    return [[d.name, d.source, d.pages, d.added.replace("T", " ")] for d in LIB.documents()]


def add_document(file, name, progress=gr.Progress()):
    if not file:
        raise gr.Error("Choose a PDF or an image first.")
    name = (name or "").strip() or Path(file).stem
    try:
        pages = ingest(LIB, name, file, progress=lambda done, total, msg: progress(done / total, desc=msg))
    except ValueError as e:
        raise gr.Error(str(e)) from None
    names = doc_names()
    return (f"✅ Added **{name}** ({pages} page{'s' if pages != 1 else ''}). Ask about it in the **Chat** tab.",
            library_table(), gr.update(choices=names, value=name), gr.update(choices=names, value=None), None, "")


def delete_document(name):
    if not name:
        raise gr.Error("Pick the document to delete.")
    LIB.delete(name)
    names = doc_names()
    return (f"🗑️ Deleted **{name}**.", library_table(),
            gr.update(choices=names, value=names[0] if names else None), gr.update(choices=names, value=None))


def details_markdown(ans: qa.Answer) -> str:
    lines = []
    if ans.intent:
        lines.append(f"**Route:** {INTENT_LABEL.get(ans.intent, ans.intent)}")
    if ans.pages:
        lines.append(f"**Pages used:** {', '.join(map(str, ans.pages))}")
    if ans.refused:
        lines.append("**Guard:** the document does not cover this question, so no answer was invented.")
    if ans.code:
        lines.append(f"**Calculator code** (run in a restricted sandbox):\n```python\n{ans.code}\n```")
    if ans.calc_output:
        lines.append(f"**Calculator output:** `{ans.calc_output}`")
    return "\n\n".join(lines)


def respond(message, history, document):
    message = (message or "").strip()
    if not document:
        raise gr.Error("Pick a document first, or add one in the Library tab.")
    if not message:
        yield "", history, gr.update(), gr.update()
        return
    prior = [{"role": m["role"], "content": m["content"]} for m in history if isinstance(m.get("content"), str)]
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": ""}]
    for ans in qa.ask_stream(LIB, document, message, prior):
        history[-1]["content"] = ans.text or f"_{ans.status}_"
        gallery = [(img, f"Page {p}") for img, p in zip(ans.images, ans.pages)]
        yield "", history, gallery, details_markdown(ans)


with gr.Blocks(title="Vision RAG", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📄 Vision RAG\nAsk questions about PDFs and photos. Pages are read by a local "
                f"vision-language model (`{config.VISION_MODEL}` via Ollama); nothing leaves your computer.")
    with gr.Tab("Chat"):
        with gr.Row():
            with gr.Column(scale=3):
                names = doc_names()
                doc = gr.Dropdown(choices=names, value=names[0] if names else None, label="Document")
                chat = gr.Chatbot(type="messages", height=460, label="Conversation")
                with gr.Row():
                    question = gr.Textbox(placeholder="Ask a question about the document...", show_label=False,
                                          scale=5, autofocus=True)
                    ask = gr.Button("Ask", variant="primary", scale=1)
            with gr.Column(scale=2):
                info = gr.Markdown()
                gallery = gr.Gallery(label="Pages the answer is based on", columns=2, height=420,
                                     object_fit="contain")
    with gr.Tab("Library"):
        with gr.Row():
            with gr.Column():
                upload = gr.File(label="PDF or image", file_types=[".pdf", ".png", ".jpg", ".jpeg"])
                name = gr.Textbox(label="Name", placeholder="e.g. Physics notes (defaults to the file name)")
                add = gr.Button("Add to library", variant="primary")
                status = gr.Markdown()
            with gr.Column():
                table = gr.Dataframe(headers=["Name", "File", "Pages", "Added"], value=library_table(),
                                     interactive=False)
                to_delete = gr.Dropdown(choices=doc_names(), label="Delete a document")
                delete = gr.Button("Delete", variant="stop")

    ask.click(respond, [question, chat, doc], [question, chat, gallery, info])
    question.submit(respond, [question, chat, doc], [question, chat, gallery, info])
    doc.change(lambda: ([], [], ""), None, [chat, gallery, info])
    add.click(add_document, [upload, name], [status, table, doc, to_delete, upload, name])
    delete.click(delete_document, [to_delete], [status, table, doc, to_delete])


if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", allowed_paths=[str(config.DATA_DIR)])
