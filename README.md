# GenAI_RAG_Architecture
# Garden RAG (LangChain + LanceDB)

CSV columns: post, comments, date, crop, disease  (aliases accepted: text, timestamp, diseases)

    pip install -r requirements.txt

    $env:EMBED_MODEL="BAAI/bge-small-en-v1.5"; $env:DB_DIR="db_small"; python ingest.py posts.csv

    $env:EMBED_MODEL="BAAI/bge-base-en-v1.5";  $env:DB_DIR="db_base";  python ingest.py posts.csv
    # rebuild index with two different embedding models (--append to add new posts, --southern)
    ollama pull qwen3:4b-instruct-2507-q4_k_m


    $env:DB_DIR="db_base"; python ask.py "how do I treat early blight on tomatoes?"
    $env:DB_DIR="db_base"; python ask.py "..." --no-llm            # inspect retrieval only
    $env:DB_DIR="db_base"; python evaluate.py questions.csv --k 3   # retrieval hit-rate (question,crop,disease)

    python llm_compare.py questions.csv 

Settings (models, chunk size) are in config.py

