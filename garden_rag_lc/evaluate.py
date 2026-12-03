"""Retrieval check. questions.csv columns: question, crop, disease (expected labels; blank = ignore).

  python evaluate.py questions.csv --k 6
A question is a hit if any retrieved chunk matches the expected crop and disease.
Run this before judging answer quality, and re-run after changing models or chunking.
"""
import argparse

import pandas as pd

from rag import GardenRetriever, get_embeddings

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--k", type=int, default=6)
a = ap.parse_args()

ret = GardenRetriever.from_db(get_embeddings(), k=a.k, seasonal=False)
qs = pd.read_csv(a.csv).fillna("")
hits = 0
for r in qs.itertuples():
    docs = ret.invoke(r.question)
    ok = any((not r.crop or r.crop.lower() in d.metadata["crop"])
             and (not r.disease or r.disease.lower() in d.metadata["disease"]) for d in docs)
    hits += ok
    print(("HIT  " if ok else "MISS ") + r.question)
print(f"\nhit@{a.k}: {hits}/{len(qs)} = {hits / max(len(qs), 1):.0%}")
