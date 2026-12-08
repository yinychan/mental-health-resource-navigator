from ollama import chat
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from retrieval.data_loader import load_corpus
from retrieval.dense_retrieval import DenseRetriever
from retrieval.bm25 import BM25Retriever
from utils.chunking import get_chunks

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

try:
    corpus = load_corpus(processed_path="data/processed/clean_data_merged.json")
    chunks = get_chunks(corpus) # we need the rag_summarizer (LLM) to respond with more accurate summary based on the given sources, so we need to break up the raw_content to chunks
except Exception as e:
        print(f"An error occurred (chunks): {str(e)}")       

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

    response = chat(
        model=model,
        messages=messages,
        options={"temperature": 0.1, "num_predict": 400}
    )
    return response["message"]["content"]

class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1)
    retrieval: str = "bm25"

@app.post("/search")
def search(request: SearchRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=422, detail="Query cannot be blank")

    try:
        match request.retrieval:
            case "bm25":
                retriever = BM25Retriever(chunks)
            case "dense":
                retriever = DenseRetriever(chunks)
                # TODO change up the denseretriever so it can accept chunks
            case "hybrid":
                pass
            case _:
                retriever = BM25Retriever(chunks) # baseline
    except Exception as e:
        print(f"An error occurred (retriever): {str(e)}")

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
        ]
    }