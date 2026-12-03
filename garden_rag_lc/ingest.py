"""CSV (post, comments, date, crop, disease) -> LangChain Documents -> LanceDB.

Usage:
  python ingest.py posts.csv            # rebuild the table
  python ingest.py posts.csv --append   # add only posts not already indexed
  python ingest.py posts.csv --southern # southern-hemisphere seasons

`comments` may be a JSON list, a Python-style list, or text joined by '|||' or newlines.
`crop` / `disease` may hold several labels separated by , ; / |
"""
import argparse
import ast
import hashlib
import json
import re

import lancedb
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, DB_DIR, TABLE
from rag import get_embeddings, norm_labels

ALIASES = {"post": ["post", "text", "content"], "comments": ["comments", "comment"],
           "date": ["date", "timestamp", "data"], "crop": ["crop", "crops"],
           "disease": ["disease", "diseases"]}


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c.strip().lower(): c for c in df.columns}
    out = {}
    for want, names in ALIASES.items():
        hit = next((lower[n] for n in names if n in lower), None)
        if hit is None:
            raise SystemExit(f"Missing column '{want}'. Found: {list(df.columns)}")
        out[want] = df[hit]
    return pd.DataFrame(out)


def parse_date(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    if num.notna().any():
        out = pd.to_datetime(num, unit="ms" if num.dropna().median() > 1e11 else "s",
                             utc=True, errors="coerce")
    rest = num.isna()
    if rest.any():
        out[rest] = pd.to_datetime(s[rest].astype(str), utc=True, errors="coerce", format="mixed")
    return out


def clean(t) -> str:
    t = "" if t is None or (isinstance(t, float) and t != t) else str(t)
    t = re.sub(r"\bSee more\b", " ", t)
    t = re.sub(r"https?://\S+", "[link]", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def parse_comments(v) -> list[str]:
    if v is None or (isinstance(v, float) and v != v) or str(v).strip() == "":
        return []
    s = str(v).strip()
    if s[0] == "[":
        for loader in (json.loads, ast.literal_eval):
            try:
                return [c for c in (clean(x) for x in loader(s)) if len(c) > 2]
            except Exception:
                pass
    parts = s.split("|||") if "|||" in s else s.split("\n")
    return [c for c in (clean(p) for p in parts) if len(c) > 2]


def season(m: int, southern: bool) -> str:
    s = ["winter", "winter", "spring", "spring", "spring", "summer",
         "summer", "summer", "fall", "fall", "fall", "winter"][m - 1]
    return {"winter": "summer", "summer": "winter", "spring": "fall", "fall": "spring"}[s] if southern else s


def to_documents(row, post_id: int, splitter, southern: bool) -> list[Document]:
    crop, disease = norm_labels(row.crop), norm_labels(row.disease)
    date = row.date
    header = (f"Crop: {crop.strip('|').replace('|', ', ')} | "
              f"Disease: {disease.strip('|').replace('|', ', ')} | Date: {date:%Y-%m-%d}")
    body = f"POST: {row.post}"
    if row.comments:
        body += "\n\nCOMMENTS:\n" + "\n".join(f"- {c}" for c in row.comments)
    docs = []
    for i, piece in enumerate(splitter.split_text(body)):
        ctx = "" if i == 0 else f"(continued) Post excerpt: {row.post[:200]}\n"
        docs.append(Document(page_content=f"{header}\n{ctx}{piece}", metadata={
            "post_id": post_id, "chunk": i, "crop": crop, "disease": disease,
            "date": f"{date:%Y-%m-%d}", "year": int(date.year), "month": int(date.month),
            "season": season(date.month, southern), "post_hash": row.h}))
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--southern", action="store_true")
    a = ap.parse_args()

    df = map_columns(pd.read_csv(a.csv))
    n0 = len(df)
    df["post"] = df["post"].map(clean)
    df["comments"] = df["comments"].map(parse_comments)
    df["date"] = parse_date(df["date"])
    bad_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    df = df[df["post"].str.len() >= 20]
    df["h"] = df["post"].map(lambda t: hashlib.md5(re.sub(r"\W+", "", t.lower()).encode()).hexdigest())
    df = df.drop_duplicates("h").sort_values("date").reset_index(drop=True)

    db = lancedb.connect(DB_DIR)
    next_id = 0
    if a.append and TABLE in db.table_names():
        existing = db.open_table(TABLE).to_arrow().select(["post_id", "post_hash"]).to_pandas()
        df = df[~df["h"].isin(set(existing["post_hash"]))]
        next_id = int(existing["post_id"].max()) + 1
    if df.empty:
        print("Nothing new to index.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=["\n- ", "\n\n", "\n", ". ", " ", ""])
    docs = [d for i, r in enumerate(df.itertuples(), start=next_id)
            for d in to_documents(r, i, splitter, a.southern)]
    vectors = get_embeddings().embed_documents([d.page_content for d in docs])

    rows = [{"vector": v, "text": d.page_content, **d.metadata} for v, d in zip(vectors, docs)]
    if a.append and TABLE in db.table_names():
        tbl = db.open_table(TABLE)
        tbl.add(rows)
    else:
        tbl = db.create_table(TABLE, data=rows, mode="overwrite")
    tbl.create_fts_index("text", replace=True)
    print(f"rows in: {n0} | bad dates: {bad_dates} | new posts: {len(df)} | chunks: {len(docs)} "
          f"| table total: {tbl.count_rows()}")


if __name__ == "__main__":
    main()
