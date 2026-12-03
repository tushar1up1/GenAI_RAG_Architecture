"""Ask questions.

  python ask.py "how do I treat early blight on tomatoes?"
  python ask.py "powdery mildew on squash" --no-llm     # show retrieved chunks only
  python ask.py                                          # interactive mode
"""
import argparse

from config import LLM_MODEL
from rag import GardenRetriever, build_chain, get_embeddings, get_llm
from huggingface_hub import login
login(token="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")




def show_sources(docs):
    seen = set()
    print("\nSources:")
    for d in docs:
        m = d.metadata
        if m["post_id"] in seen:
            continue
        seen.add(m["post_id"])
        print(f"  [P{m['post_id']}] {m['date']} | crop: {m['crop']} | disease: {m['disease']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-season", action="store_true")
    a = ap.parse_args()

    retriever = GardenRetriever.from_db(get_embeddings(), k=a.k, seasonal=not a.no_season)
    chain = None if a.no_llm else build_chain(retriever, get_llm(a.model))

    def run(q):
        if chain is None:
            docs = retriever.invoke(q)
            for d in docs:
                print(f"\n[P{d.metadata['post_id']}] {d.page_content[:400]}")
            return
        out = chain.invoke(q)
        print("\n" + out["answer"])
        show_sources(out["docs"])

    if a.question:
        run(a.question)
    else:
        while (q := input("\nQuestion (blank to quit): ").strip()):
            run(q)


if __name__ == "__main__":
    main()
