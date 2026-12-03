# Garden RAG (LangChain + LanceDB)

CSV columns: post, comments, date, crop, disease  (aliases accepted: text, timestamp, diseases)

    pip install -r requirements.txt
    python ingest.py posts.csv              # rebuild index  (--append to add new posts, --southern)
    ollama pull qwen2.5:7b
    python ask.py "how do I treat early blight on tomatoes?"
    python ask.py "..." --no-llm            # inspect retrieval only
    python evaluate.py questions.csv        # retrieval hit-rate (question,crop,disease)

Settings (models, chunk size) are in config.py. sample_posts.csv shows the expected format.
