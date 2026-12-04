"""Command-line interface (the original menu). The web interface is app.py.

    python main.py
"""
import os

from vision_rag import qa
from vision_rag.ingest import ingest
from vision_rag.library import Library


def choose(library: Library, prompt: str) -> str | None:
    docs = library.documents()
    if not docs:
        print("Your library is empty.")
        return None
    for i, d in enumerate(docs, 1):
        print(f"{i}. {d.name}  ({d.pages} pages, {d.source})")
    try:
        index = int(input(prompt)) - 1
        return docs[index].name if 0 <= index < len(docs) else None
    except ValueError:
        return None


def chat(library: Library, name: str) -> None:
    history: list[dict] = []
    while True:
        question = input(f"\nAsk '{name}' a question (or 'back'): ").strip()
        if question.lower() in {"back", "quit", "exit"}:
            return
        if not question:
            continue
        printed, status = 0, ""
        for ans in qa.ask_stream(library, name, question, history):
            if ans.status and ans.status != status:
                status = ans.status
                print(f"  [{ans.intent or '...'}] {status}")
            print(ans.text[printed:], end="", flush=True)
            printed = len(ans.text)
        print()
        if ans.pages:
            print(f"  (pages used: {', '.join(map(str, ans.pages))})")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": ans.text}]


def main() -> None:
    library = Library()
    while True:
        print("\n=== VISION RAG ===\n1. Add a document or photo\n2. Chat with a document\n3. Delete a document\n4. Exit")
        option = input("Select 1-4: ").strip()
        if option == "1":
            path = input("File path: ").strip().strip('"').strip("'")
            if not os.path.exists(path):
                print("File not found.")
                continue
            name = input("Name for it (e.g. Physics_101): ").strip()
            try:
                pages = ingest(library, name, path, progress=lambda done, total, msg: print("  " + msg))
                print(f"Added '{name}' ({pages} pages).")
            except ValueError as e:
                print(e)
        elif option == "2":
            name = choose(library, "Number to chat with: ")
            if name:
                chat(library, name)
        elif option == "3":
            name = choose(library, "Number to DELETE: ")
            if name:
                library.delete(name)
                print(f"Deleted '{name}'.")
        elif option == "4":
            break


if __name__ == "__main__":
    main()
