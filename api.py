import json
from pathlib import Path
import numpy as np

from ollama import chat
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from threading import Lock

from retrieval.dense_retrieval import DenseRetriever
from retrieval.bm25 import BM25Retriever
from retrieval.hybrid_retrieval import HybridRetriever

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yinychan.github.io","https://rag.madebyyin.com","null"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# we need to load the embedded chunks from postprocess_corpus instead now.
ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "data/search_index"

with (INDEX_DIR / "chunks.json").open(encoding="utf-8") as f:
    chunks = json.load(f)

embeddings = np.load(INDEX_DIR / "embeddings.npy")

# create the retrievers once the API starts
dense_retriever = DenseRetriever(chunks, embeddings=embeddings)
bm25_retriever = BM25Retriever(chunks)
hybrid_retriever = HybridRetriever(chunks, bm25_retriever=bm25_retriever, dense_retriever=dense_retriever)     

llm_lock = Lock()

def rag_summarizer(query, results):
    model = "llama3.2:3b"

    evidence = "\n\n".join(
        f"[{item['id']}] {item['title']}\n{item['content']}"
        for item in results
    )
    system_prompt = (
        "Answer the user's specific question using only relevant facts from the evidence. "
        "Do not summarize unrelated topics. "
        "Cite factual claims with the source ID, like [17]. "
        "If the evidence does not answer the question, say that. "
        "You provide general information, not diagnosis or treatment advice."
    )

    user_prompt = f"Question: {query}\n\nEvidence:\n{evidence}"

    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": user_prompt})

    with llm_lock:
        response = chat(
            model=model,
            messages=messages,
            options={"temperature": 0.1, "num_predict": 400}
        )
    print(
        f"load={response.load_duration / 1e9:.1f}s, "
        f"prompt={response.prompt_eval_count} tokens/"
        f"{response.prompt_eval_duration / 1e9:.1f}s, "
        f"generated={response.eval_count} tokens/"
        f"{response.eval_duration / 1e9:.1f}s"
    )
    return response["message"]["content"]

class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1)
    retrieval: str = "bm25"

# Caching retriever method types
# Lock to prevent multiple threads from interrupting eachother when run concurrently
retrievers = {
    "bm25": bm25_retriever,
    "dense": dense_retriever,
    "hybrid": hybrid_retriever,
}

@app.post("/search")
def search(request: SearchRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=422, detail="Query cannot be blank")

    retriever = retrievers.get(request.retrieval, retrievers["bm25"])
    results = retriever.search(query, top_k=request.top_k)

    return {
        "summary": rag_summarizer(query, results),
        "results": [
            {
                "id": item["id"],
                "title": item["title"],
                "source": item["source"],
                "url": item["url"],
                "content": item["content"][:100],
                "score": item["score"]
            }
            for item in results
        ],
        "params": {
            "top_k": request.top_k,
            "retrieval": request.retrieval,
            "query": query
        }
    }