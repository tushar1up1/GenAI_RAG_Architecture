"""Central settings. Change here, not in the scripts."""

DB_DIR = "lancedb_data"
TABLE = "posts"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"      # small, fast on a laptop; try bge-base / nomic if needed
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge query instruction
LLM_MODEL = "qwen2.5:7b"                    # any model you've pulled with `ollama pull`

CHUNK_SIZE = 1200      # characters
CHUNK_OVERLAP = 150
