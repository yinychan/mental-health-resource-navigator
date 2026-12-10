from retrieval.data_loader import load_corpus
from retrieval.bm25 import BM25Retriever
from retrieval.dense_retrieval import DenseRetriever

class HybridRetriever:
    def __init__(self, corpus, k = 60, bm25_retriever=None, dense_retriever=None):
        self.corpus = corpus
        self.bm25 = bm25_retriever or BM25Retriever(corpus)
        self.dense = dense_retriever or DenseRetriever(corpus) # use the retriever that's passed, this should already be the embedded chunks
        self.k = k

    def search(self, query, top_k = 5):
        candidate_k = max(20, top_k)

        bm25_results = self.bm25.search(query, top_k = candidate_k)
        dense_results = self.dense.search(query, top_k = candidate_k)

        scores = {}
        resources = {}

        # combine rankings using rrf
        for results in [bm25_results, dense_results]:
            for rank, doc in enumerate(results, start = 1):
                doc_id = doc["id"]

                scores[doc_id] = scores.get(doc_id, 0) + (
                    1 / (self.k + rank)
                )

                resources[doc_id] = doc

        ranked_ids = sorted(
            scores,
            key = lambda doc_id: scores[doc_id],
            reverse = True
        )[:top_k]

        results = []

        for doc_id in ranked_ids:
            resource = resources[doc_id].copy()
            resource["score"] = scores[doc_id]
            results.append(resource)

        return results

# test hybrid retrieval using the same query as bm25 for comparison
if __name__ == "__main__":
    corpus = load_corpus()
    retriever =  HybridRetriever(corpus)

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