from retrieval.data_loader import load_corpus
from retrieval.dense_retrieval import DenseRetriever
from retrieval.bm25 import BM25Retriever

def main(retrieval="bm25", top_k=5):
    try:
        corpus = load_corpus(processed_path="data/processed/clean_data_merged.json")

        match retrieval:
            case "bm25":
                retriever = BM25Retriever(corpus)
            case "dense":
                retriever = DenseRetriever(corpus)
            case "hybrid":
                pass
            case _:
                retriever = BM25Retriever(corpus) # baseline

        query = input("Natural language query: ")
        results = retriever.search(query, top_k = top_k)
        
        """
        TODO 
        UI: 
        - large input in the middle
        - tabs: BM25, Dense, Hybrid
        - thinking icon
        - output: 
            - large input is at the top of page
            - resulting article below
            - below article is a "references" section listing the top_k

        1. a user asks "What is ADHD?"
        2. the application gives an article-like summary based on the top_k raw_content
        3. then at the bottom references the resources used to generate the answers
        """
    
    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()