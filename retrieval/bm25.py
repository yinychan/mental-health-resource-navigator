import re
from rank_bm25 import BM25Okapi
from retrieval.data_loader import load_corpus

# convert text to lowercase, split into words
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

class BM25Retriever:
    """Keyword-based retrieval using the BM25 ranking algorithm."""
    def __init__(self, corpus, k1 = 1.5, b = 0.75):
        self.corpus = corpus
        
        # tokenize the search text for each document
        self.tokenized_corpus = [
            tokenize(doc["search_text"])
            for doc in corpus
        ]
        # initialize bm25 with term frequency and length normalization parameters
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1 = k1,
            b = b
        )
    def search(self, query, top_k = 5):
        # tokenize query and calculate bm25 scores
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)

        # sort by scores, keeping top k results
        ranked_indices = sorted(
            range(len(scores)),
            key = lambda i: scores[i],
            reverse = True
        )[:top_k]

        results = []

        for i in ranked_indices:
            resource = self.corpus[i].copy()
            resource["score"] = float(scores[i])
            results.append(resource)
        return results

# test with a sample query
if __name__ == "__main__":
    corpus = load_corpus()
    retriever = BM25Retriever(corpus)

    query = "How to manage ADHD as an adult"

    results = retriever.search(query, top_k = 5)

    print(f"Query: {query}\n")

    for rank, doc in enumerate(results, start = 1):
        print(f"Rank {rank}")
        print(f"Title {doc['title']}")
        print(f"Category {doc['category']}")
        print(f"Score {doc['score']:.4f}")
        print(f"URL: {doc['url']}")
        print()


