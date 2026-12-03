"""LangChain pieces: embeddings, LanceDB-backed hybrid retriever, prompt, LCEL chain."""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

import lancedb
from lancedb.rerankers import RRFReranker
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from pydantic import Field

from config import DB_DIR, EMBED_MODEL, LLM_MODEL, QUERY_PREFIX, TABLE


# ---------- models ----------
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": QUERY_PREFIX},
    )


def get_llm(model: str = LLM_MODEL):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, temperature=0)


# ---------- label helpers (shared with ingest) ----------
def norm_labels(value) -> str:
    """'Early Blight; Late blight' -> '|early blight|late blight|' so LIKE '%|label|%' is exact."""
    if value is None or (isinstance(value, float) and value != value) or str(value).strip() == "":
        return "|unknown|"
    parts = [p.strip().lower() for p in re.split(r"[;,/|]", str(value)) if p.strip()]
    return "|" + "|".join(dict.fromkeys(parts)) + "|"


def _sql_str(s: str) -> str:
    return s.replace("'", "''")


# ---------- retriever ----------
class GardenRetriever(BaseRetriever):
    """Hybrid (vector + full-text, RRF-fused) search in LanceDB with crop/disease pre-filters.

    Filters come from the data itself: any crop/disease label found in your CSV that also appears
    in the question narrows the search. If the narrowed search finds too little, it relaxes
    (crop+disease -> crop -> disease -> no filter).
    """

    table: Any
    embeddings: Any
    k: int = 6
    fetch_k: int = 24
    min_hits: int = 3
    seasonal: bool = True
    crops: list[str] = Field(default_factory=list)
    diseases: list[str] = Field(default_factory=list)
    model_config = {"arbitrary_types_allowed": True}

    @classmethod
    def from_db(cls, embeddings, db_dir: str = DB_DIR, **kw) -> "GardenRetriever":
        table = lancedb.connect(db_dir).open_table(TABLE)
        df = table.to_arrow().select(["crop", "disease"]).to_pandas()

        def vocab(col):
            labels = {p for v in df[col] for p in v.strip("|").split("|") if p}
            return sorted(labels - {"unknown", "none"}, key=len, reverse=True)

        return cls(table=table, embeddings=embeddings, crops=vocab("crop"),
                   diseases=vocab("disease"), **kw)

    @staticmethod
    def _match(query: str, labels: list[str]) -> list[str]:
        q = query.lower()
        return [l for l in labels if re.search(r"\b" + re.escape(l) + r"(e?s)?\b", q)]

    @staticmethod
    def _where(col: str, labels: list[str]) -> str | None:
        if not labels:
            return None
        return "(" + " OR ".join(f"{col} LIKE '%|{_sql_str(l)}|%'" for l in labels) + ")"

    def _run(self, qvec, query, where):
        text_q = " ".join(re.findall(r"[A-Za-z0-9]+", query))
        try:
            s = self.table.search(query_type="hybrid").vector(qvec).text(text_q)
            if where:
                s = s.where(where, prefilter=True)
            return s.rerank(RRFReranker()).limit(self.fetch_k).to_list()
        except Exception:  # no FTS index / odd query -> vector only
            s = self.table.search(qvec)
            if where:
                s = s.where(where, prefilter=True)
            return s.limit(self.fetch_k).to_list()

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        qvec = self.embeddings.embed_query(query)
        crops, diseases = self._match(query, self.crops), self._match(query, self.diseases)
        c, d = self._where("crop", crops), self._where("disease", diseases)
        # Most specific filter first, then progressively broader, then unfiltered. Results from
        # a tighter tier always rank above looser ones; we only widen until min_hits are found.
        attempts = [w for w in ((f"{c} AND {d}" if c and d else None), c, d) if w] + [None]

        def score(r):
            s = r.get("_relevance_score", -r.get("_distance", 0.0))
            if self.seasonal and _month_dist(r["month"], dt.date.today().month) <= 1:
                s *= 1.2 if s > 0 else 0.8
            return s

        rows, seen = [], set()
        for w in attempts:
            tier = sorted(self._run(qvec, query, w), key=score, reverse=True)
            for r in tier:
                key = (r["post_id"], r["chunk"])
                if key not in seen:
                    seen.add(key)
                    rows.append(r)
            if len(rows) >= self.min_hits:
                break
        rows = rows[: self.k]
        return [Document(page_content=r["text"], metadata={
            "post_id": r["post_id"], "date": r["date"], "crop": r["crop"].strip("|"),
            "disease": r["disease"].strip("|"), "season": r["season"]}) for r in rows]


def _month_dist(a: int, b: int) -> int:
    d = abs(a - b)
    return min(d, 12 - d)


# ---------- prompt + chain ----------
PROMPT = ChatPromptTemplate.from_template("""\
You answer questions for backyard vegetable gardeners using ONLY the group posts and member
comments below. Today is {today}.

Rules:
- Cite sources as [P12] (the post id). Mention the post date when timing matters.
- This is members' experience, not official guidance: write "members report...", and say so
  when members disagree or when advice comes from a single post.
- Separate what the original poster described from what commenters recommended.
- If the posts do not answer the question, say "not covered in the group posts". Never invent
  varieties, dates, products or dosages.

POSTS:
{context}

QUESTION: {question}

ANSWER:""")


def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(f"[P{d.metadata['post_id']}] ({d.metadata['date']})\n{d.page_content}"
                              for d in docs)


def build_chain(retriever: BaseRetriever, llm):
    """question -> {question, docs, answer}. Pass any LangChain chat model as `llm`."""
    answer = (
        RunnableLambda(lambda x: {"context": format_docs(x["docs"]), "question": x["question"],
                                  "today": dt.date.today().isoformat()})
        | PROMPT | llm | StrOutputParser()
    )
    return (RunnableParallel(docs=retriever, question=RunnablePassthrough())
            | RunnablePassthrough.assign(answer=answer))
