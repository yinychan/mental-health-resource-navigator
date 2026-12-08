from ollama import chat
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from retrieval.data_loader import load_corpus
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
    retriever = BM25Retriever(chunks)
except Exception as e:
    print(f"An error occurred: {str(e)}")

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

    # all_content = "\n".join(
    #     f"Title: {result["title"]}\n{result["content"]}" 
    #     for result in results if result["content"]
    # )

    # system_prompt = (
    #     "You are a mental health professional, so answer as if you're a professional. "
    #     "The given sources, the articles or video transcripts, are the only knowledge you have on the subject. "
    #     "Answer the question using only the sources given to you. "
    #     "Give a concise 2-paragraph summary. "
    #     "Answer like you're a mental health professional; do not write an introduction or preamble. "
    #     "Do not introduce, describe, or announce the answer or the sources"
    #     "Do not include a title, heading, greeting, conclusion, or follow-up offer. Do not restate the question. "
    #     "If the given articles don't support an answer, give no response."
    # )
    # user_prompt = (
    #     f"Question: {query}\n\n"
    #     f"Articles your answer will be based on:\n{all_content}"
    # )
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