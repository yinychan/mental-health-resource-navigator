from ollama import chat
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from threading import Lock

from retrieval.data_loader import load_corpus
from retrieval.dense_retrieval import DenseRetriever
from retrieval.bm25 import BM25Retriever
from retrieval.hybrid_retrieval import HybridRetriever
from utils.chunking import get_chunks

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yinychan.github.io","https://rag.madebyyin.com","null"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

try:
    corpus = load_corpus(processed_path="data/processed/clean_data_merged.json")
    chunks = get_chunks(corpus) # we need the rag_summarizer (LLM) to respond with more accurate summary based on the given sources, so we need to break up the raw_content to chunks
except Exception as e:
    print(f"An error occurred (chunks): {str(e)}")       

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
retrievers = {}
retriever_lock = Lock()

def get_retriever(method):
    if method not in ("bm25", "dense", "hybrid"):
        method = "bm25"

    with retriever_lock:
        if method not in retrievers:
            match method:
                case "bm25":
                    retrievers[method] = BM25Retriever(chunks)
                case "dense":
                    retrievers[method] = DenseRetriever(chunks)
                case "hybrid":
                    retrievers[method] = HybridRetriever(chunks)

        return retrievers[method]

@app.post("/search")
def search(request: SearchRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=422, detail="Query cannot be blank")

    retriever = get_retriever(request.retrieval)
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