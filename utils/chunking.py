import re

def get_chunks(resources, max_chars=1200):
    chunks = []

    for resource in resources:
        sentences = re.split(
            r"(?<=[.!?])\s+",
            resource["content"].strip()
        )

        pieces = []
        current = ""

        for sentence in sentences:
            if current and len(current) + len(sentence) + 1 > max_chars:
                pieces.append(current)
                current = ""

            if len(sentence) > max_chars:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.extend(
                    sentence[i:i + max_chars]
                    for i in range(0, len(sentence), max_chars)
                )
            else:
                current = f"{current} {sentence}".strip()

        if current:
            pieces.append(current)

        for index, text in enumerate(pieces):
            chunk = resource.copy()
            chunk["chunk_id"] = index
            chunk["content"] = text
            chunk["search_text"] = (
                f"{resource['title']} {resource['category']} "
                f"{' '.join(resource.get('tags', []))} {text}"
            )
            chunks.append(chunk)

    return chunks