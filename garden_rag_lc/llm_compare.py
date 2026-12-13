import sys, re, time, datetime as dt
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from rag import GardenRetriever, PROMPT, format_docs, get_embeddings, get_llm

MODELS = ["qwen2.5:7b", "qwen3:4b-instruct-2507-q4_K_M"]
questions = pd.read_csv(sys.argv[1])["question"]
retriever = GardenRetriever.from_db(get_embeddings(), k=6, seasonal=False)
chains = {m: PROMPT | get_llm(m) | StrOutputParser() for m in MODELS}

rows = []
for q in questions:
    docs = retriever.invoke(q)                      # retrieved once, shared by both models
    ids = {str(d.metadata["post_id"]) for d in docs}
    ctx = format_docs(docs)
    for m, chain in chains.items():
        t = time.time()
        ans = chain.invoke({"context": ctx, "question": q,
                            "today": dt.date.today().isoformat()})
        cited = set(re.findall(r"\[P(\d+)\]", ans))
        rows.append({"question": q, "model": m, "seconds": round(time.time() - t, 1),
                     "n_cited": len(cited), "bad_cites": len(cited - ids),
                     "has_think_tags": "<think>" in ans, "answer": ans})
pd.DataFrame(rows).to_csv("./data/llm_compare.csv", index=False)