import json
from pathlib import Path

def load_corpus(
    curated_path = "data/curated.json",
    processed_path = None
):

    with open(curated_path, encoding="utf-8") as f:
        curated = json.load(f)

    # Find the latest preprocsessed dataset
    if processed_path is None:
        files = sorted(
            Path("data/processed").glob("clean_data_*.json")
        )
        processed_path = files[-1] if files else None

    processed = []

    if processed_path:
        with open(processed_path, encoding="utf-8") as f:
            processed = json.load(f)
    # Match preprocessed resources by ID
    processed_by_id = {
        doc["id"]: doc for doc in processed
    }

    corpus = []

    for doc in curated:
        if doc["id"] not  in processed_by_id:
            continue
        resource = doc.copy()

        extracted = processed_by_id.get(doc["id"], {})
        raw_content = extracted.get("raw_content", "").strip()
        description = doc.get("description", "")

        resource["content"] = raw_content or description

        resource["content_source"] = (
            "processed" if raw_content else "curated"
        )

        # Combine searchable fields
        resource["search_text"] = " ".join([
            doc.get("title", ""),
            doc.get("category", ""),
            " ".join(doc.get("tags", [])),
            resource["content"]
        ])

        corpus.append(resource)
    return corpus

if __name__ == "__main__":
    corpus = load_corpus()

    processed_count = sum(
        doc["content_source"] == "processed"
        for doc in corpus
    )

    print(f"Total resources: {len(corpus)}")
    print(f"Processed resources: {processed_count}")
    print(f"Fallback resources: {len(corpus) - processed_count}")

    print("\nSample resource:")
    print("ID:", corpus[0]["id"])
    print("Title", corpus[0]["title"])
    print("Content source:", corpus[0]["content_source"])
    print("Search text:", corpus[0]["search_text"][:500])