from ollama import chat
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retrieval.data_loader import load_corpus
from retrieval.bm25 import BM25Retriever

app = FastAPI()

try:
    corpus = load_corpus(processed_path="data/processed/clean_data_merged.json")
    retriever = BM25Retriever(corpus)
except Exception as e:
    print(f"An error occurred: {str(e)}")

def rag_summarizer(query, results):
    model = "llama3.2:3b"
    num_ctx = 65536
    
    all_content = "\n".join(
        f"Title: {result["title"]}\n{result["content"]}" 
        for result in results if result["content"]
    )

    system_prompt = (
        "Answer the question about a mental health subject "
        "using only the articles or video transcripts given to you. "
        "Give a concise 2-paragraph summary. "
        "Start with the direct answer; do not write an introduction or preamble. "
        "Do not include a title, heading, bullets, greeting, conclusion, or follow-up offer. Do not restate the question. "
        "If the given articles don't support an answer, give no response."
    )
    user_prompt = (
        f"Question: {query}\n\n"
        f"Articles your answer will be based on:\n{all_content}"
    )
    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": user_prompt})

    response = chat(
        model=model,
        messages=messages,
        options={"temperature": 0.1, "num_predict": 250}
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

    results = retriever.search(query, top_k=request.top_k)

    return {
        "summary": rag_summarizer(query, results),
        "results": [
            {
                "id": item["id"],
                "title": item["title"],
                "url": item["url"],
                "content": item["content"][:100],
                "score": item["score"]
            }
            for item in results
        ]
    }