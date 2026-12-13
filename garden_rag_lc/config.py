"""Central settings. Change here, not in the scripts."""

import os
DB_DIR = os.getenv("DB_DIR", "db_base")
EMBED_MODEL=os.getenv("EMBED_MODEL","BAAI/bge-base-en-v1.5")
TABLE = "posts"

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge query instruction
LLM_MODEL = "qwen3:4b-instruct-2507-q4_k_m"                    # any model you've pulled with `ollama pull`

CHUNK_SIZE = 1200      # characters
CHUNK_OVERLAP = 150
