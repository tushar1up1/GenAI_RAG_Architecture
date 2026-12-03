import sys
from rag import GardenRetriever, build_chain, get_embeddings, get_llm

q = sys.argv[1]
llm = get_llm()                      # same model and temperature 0 for both runs
retriever = GardenRetriever.from_db(get_embeddings())

print("=== LLM ONLY (no group posts) ===")
print(llm.invoke(q).content)

out = build_chain(retriever, llm).invoke(q)
print("\n=== RAG (grounded in group posts) ===")
print(out["answer"])
print("\nSources:", ", ".join(f"P{d.metadata['post_id']}" for d in out["docs"]))