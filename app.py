"""Run a local Gradio session. No cloud request until the first question."""
from pathlib import Path
from uuid import uuid4

import gradio as gr

from agent import ask, build_graph
from providers import ConfigError


def reset():
    return None, [], [], ""


def respond(text, files, session, history, rows):
    if not files:
        raise gr.Error("Upload at least one searchable PDF.")
    if not text.strip() or len(text) > 2000:
        raise gr.Error("Enter 1 to 2000 characters.")
    if len(files) > 5:
        raise gr.Error("Upload at most five PDFs.")
    try:
        if session is None or session[0] != tuple(files):
            session = (tuple(files), build_graph(files), uuid4().hex)
            history, rows = [], []
        answer, calls = ask(session[1], text, session[2])
    except ConfigError as exc:
        raise gr.Error(str(exc)) from None
    except Exception as exc:
        raise gr.Error(f"{type(exc).__name__}: check PDFs and provider access, then reset.") from None
    history = list(history) + [{"role": "user", "content": text},
                               {"role": "assistant", "content": answer}]
    rows = list(rows) + [[len(rows) + 1, " → ".join(calls) or "Direct answer"]]
    return session, history, rows, ""


with gr.Blocks(title="Document research") as demo:
    session = gr.State(None, time_to_live=3600)
    rows = gr.State([])
    gr.Markdown("# Document research\nAsk about up to five PDFs. Questions, chat history and retrieved "
                "passages go to your cloud provider. Use non-sensitive documents.")
    with gr.Row():
        with gr.Column(scale=2):
            chat = gr.Chatbot(label="Answers with page references", height=430,
                              render_markdown=False)
            question = gr.Textbox(label="Question", placeholder="How long is the standard loan?")
            send = gr.Button("Ask", variant="primary")
        with gr.Column():
            files = gr.File(label="PDFs · changing files resets chat", file_types=[".pdf"],
                            file_count="multiple", type="filepath")
            panel = gr.Dataframe(headers=["Turn", "Tools requested"], datatype=["number", "str"],
                                 interactive=False, label="Tool history")
            clear = gr.Button("New conversation")

    def update(*args):
        state, messages, log, text = respond(*args)
        return state, messages, log, text, log

    outputs = [session, chat, rows, question, panel]
    gr.on([send.click, question.submit], update, [question, files, session, chat, rows],
          outputs, concurrency_id="chat", concurrency_limit=1)
    gr.on([files.change, clear.click], lambda: (*reset(), []), outputs=outputs,
          concurrency_id="chat", concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, max_file_size="10mb",
                blocked_paths=[str(Path(__file__).with_name(".env").resolve())])

