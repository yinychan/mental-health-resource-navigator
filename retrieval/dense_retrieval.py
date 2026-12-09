import ollama
import numpy as np
from retrieval.data_loader import load_corpus

class DenseRetriever:
    def __init__(self, corpus, model_name = "nomic-embed-text"):
        self.corpus = corpus
        self.model_name = model_name

        # use the same search text as bm25
        self.documents = [
            "search_document: " + doc["search_text"]
            for doc in corpus
        ]

        ## START need to be able to pass in chunks instead of entire document
        embeddings = []
        batch_size = 8

        for start in range(0, len(self.documents), batch_size):
            # embedding 8 sentences at a time instead of the entire document
            print("Generating chunk embedding")
            batch = self.documents[start:start + batch_size] 
            response = ollama.embed(model=self.model_name, input=batch)

            # collecting vectors in document order
            embeddings.extend(response["embeddings"])  
        
        # convert embeddings into matrix
        self.embeddings = np.array(embeddings)
        ## END 
        
        # use ollama to convert each document into a vector embedding
        # the search_document prefix tells the model we are embedding documents
        # print("Generating document embeddings")
        # response = ollama.embed(
        #     model = self.model_name,
        #     input = self.documents
        # )

        # convert the returned embeddings into a numpy array
        # self.embeddings = np.array(response["embeddings"])
        # normalize document embeddings to calculate cosine similarity
        self.embeddings = self.embeddings / np.linalg.norm(
            self.embeddings, axis = 1, keepdims = True
        )

    def search(self, query, top_k = 5):
        response = ollama.embed(
            model = self.model_name,
            input = "search_query: " + query
        )

        query_embedding = np.array(response["embeddings"][0])

        # normalize query embedding
        query_embedding = query_embedding / np.linalg.norm(
            query_embedding
        )

        scores = self.embeddings @ query_embedding

        # sort document indices by their similarity scores and keep the top k most relevant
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

# test dense retrieval using the same query as bm25 for comparison
if __name__ == "__main__":
    corpus = load_corpus()
    retriever = DenseRetriever(corpus)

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

