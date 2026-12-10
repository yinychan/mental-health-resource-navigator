import argparse
import json
from pathlib import Path

from retrieval.data_loader import load_corpus

parser = argparse.ArgumentParser()
parser.add_argument(
    "method",
    choices=["bm25", "dense"]
)
args = parser.parse_args()

corpus = load_corpus(
    processed_path="data/processed/clean_data_merged.json"
)

queries = json.loads(
    Path("evaluation/evaluation_queries.json").read_text()
)

doc_ids = {doc["id"] for doc in corpus}

assert len(corpus) == 146
assert len(doc_ids) == 146
assert len(queries) == 25
assert len({q["id"] for q in queries}) == 25

if args.method == "bm25":
    from retrieval.bm25 import BM25Retriever
    retriever = BM25Retriever(corpus)

else:
    from retrieval.dense_retrieval import DenseRetriever
    retriever = DenseRetriever(corpus)

rankings = {}

for q in queries:
    results = retriever.search(
        q["query"],
        top_k=10
    )

    ids = [doc["id"] for doc in results]

    assert len(ids) == 10
    assert len(set(ids)) == 10
    assert set(ids) <= doc_ids

    rankings[str(q["id"])] = ids

    print(f'Query {q["id"]}: {ids}')

output = Path(f"evaluation/evaluation_results/{args.method}_rankings.json")

output.write_text(
    json.dumps(rankings, indent=2) + "\n"
)

print(f"\nMethod: {args.method}")
print(f"Total queries: {len(rankings)}")
print(f"Results saved to {output}")
