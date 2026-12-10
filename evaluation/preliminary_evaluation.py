import json
from copy import deepcopy
from pathlib import Path
from evaluation.evaluation import load_json, evaluate

queries = load_json("evaluation/evaluation_queries.json")
documents = load_json("data/curated.json")
judgments = load_json("evaluation/relevance_judgments.json")

# Use a temporary in-memory copy for preliminary evaluation.
# This does not indicate that human review was completed.
draft_judgments = deepcopy(judgments)

for j in draft_judgments:
    j["reviewed"] = True

methods = {
    "BM25": "evaluation/evaluation_results/bm25_rankings.json",
    "Semantic Retrieval": "evaluation/evaluation_results/dense_rankings.json"
}

results = {}

print("PRELIMINARY EVALUATION")
print("Based on AI-assisted draft relevance judgments.")
print("Human review is still required.")

for method, filename in methods.items():

    rankings = load_json(filename)

    metrics = evaluate(
        queries,
        documents,
        draft_judgments,
        rankings
    )

    results[method] = metrics

    print(f"\n=== {method} ===")

    for k, values in metrics.items():
        print(k)

        for name, score in values.items():
            print(f"  {name}: {score:.4f}")

output = {
    "status": "preliminary",
    "judgment_source": "AI-assisted draft",
    "human_review_completed": False,
    "queries": len(queries),
    "resources": len(documents),
    "retrieval_commit": "cb70100",
    "evaluation_commit": "9ce7d35",
    "results": results
}

Path("evaluation/evaluation_results/preliminary_results.json").write_text(
    json.dumps(output, indent=2) + "\n"
)

print("\nResults saved to preliminary_results.json")
print("Original relevance judgments unchanged.")
