import json
from pathlib import Path

import numpy as np

from retrieval.data_loader import load_corpus
from retrieval.dense_retrieval import DenseRetriever
from utils.chunking import get_chunks

ROOT = Path(__file__).resolve().parent
PROCESSED_PATH = ROOT / "data/processed/clean_data_merged.json" # take the cleaned corpus
INDEX_DIR = ROOT / "data/search_index" # cache the embedded chunks here
CHUNK_SIZE = 1200

def postprocess_corpus():
    corpus = load_corpus(processed_path=str(PROCESSED_PATH))
    chunks = get_chunks(corpus, max_chars=CHUNK_SIZE)

    if not chunks:
        raise ValueError("No chunks were created; check the processed corpus.")

    # embed each chunk
    retriever = DenseRetriever(chunks)

    # save vectors + their matching chunks
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", retriever.embeddings)

    with (INDEX_DIR / "chunks.json").open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    # capture metadata to know how this index was built
    metadata = {
        "model_name": retriever.model_name,
        "chunk_size": CHUNK_SIZE,
        "chunk_count": len(chunks),
        "embedding_dimensions": int(retriever.embeddings.shape[1]),
    }
    with (INDEX_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved index for {len(chunks)} chunks to {INDEX_DIR}")

if __name__ == "__main__":
    postprocess_corpus()