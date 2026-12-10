import argparse
import json
from math import log2, isclose
from statistics import mean
from pathlib import Path


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def metrics_at_k(ranked_ids, relevance, k):
    grades = [relevance.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    hits = sum(g > 0 for g in grades)
    total_relevant = sum(g > 0 for g in relevance.values())

    precision = hits / k
    recall = hits / total_relevant if total_relevant else 0.0

    dcg = sum(
        (2**g - 1) / log2(i + 2)
        for i, g in enumerate(grades)
    )

    ideal = sorted(relevance.values(), reverse=True)[:k]

    idcg = sum(
        (2**g - 1) / log2(i + 2)
        for i, g in enumerate(ideal)
    )

    return {
        'Precision': precision,
        'Recall': recall,
        'nDCG': dcg / idcg if idcg else 0.0
    }


def evaluate(queries, documents, judgments, rankings, ks=(3, 5, 10)):
    qids = {q['id'] for q in queries}
    docids = {d['id'] for d in documents}
    by_query = {j['query_id']: j for j in judgments}

    if len(by_query) != len(judgments) or set(by_query) != qids:
        raise ValueError(
            'Judgments must contain each query exactly once.'
        )

    if set(rankings) != {str(qid) for qid in qids}:
        raise ValueError(
            'Rankings must contain exactly the evaluation query IDs.'
        )

    for qid in sorted(qids):
        j = by_query[qid]

        if j['reviewed'] is not True:
            raise ValueError(
                f'Query {qid}: judgments not finished.'
            )

        rel = {
            int(d): g
            for d, g in j['relevance'].items()
        }

        if not set(rel) <= docids or any(
            type(g) is not int or g not in (1, 2)
            for g in rel.values()
        ):
            raise ValueError(
                f'Query {qid}: invalid relevance labels.'
            )

        if not rel:
            raise ValueError(
                f'Query {qid}: no relevant documents; review query before evaluation.'
            )

        ranked = rankings[str(qid)]

        if (
            not isinstance(ranked, list)
            or any(
                type(d) is not int or d not in docids
                for d in ranked
            )
            or len(ranked) != len(set(ranked))
        ):
            raise ValueError(
                f'Query {qid}: invalid or duplicate ranked IDs.'
            )

        if len(ranked) < min(max(ks), len(docids)):
            raise ValueError(
                f'Query {qid}: not enough ranked results.'
            )

    results = {}

    for k in ks:
        rows = [
            metrics_at_k(
                rankings[str(qid)],
                {
                    int(d): g
                    for d, g in by_query[qid]['relevance'].items()
                },
                k
            )
            for qid in sorted(qids)
        ]

        results[f'@{k}'] = {
            name: mean(row[name] for row in rows)
            for name in rows[0]
        }

    return results


def self_test():
    r = metrics_at_k([2, 3, 1], {1: 2, 2: 1}, 2)

    assert isclose(r['Precision'], 0.5)
    assert isclose(r['Recall'], 0.5)
    assert isclose(r['nDCG'], 1 / (3 + 1 / log2(3)))

    assert all(
        isclose(x, 1.0)
        for x in metrics_at_k(
            [1, 2], {1: 2, 2: 1}, 2
        ).values()
    )

    assert all(
        isclose(x, 0.0)
        for x in metrics_at_k(
            [3, 4], {1: 2, 2: 1}, 2
        ).values()
    )

    print('All metric tests passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--rankings')

    args = parser.parse_args()

    if args.self_test:
        self_test()

    elif args.rankings:
        results = evaluate(
            load_json('evaluation_queries.json'),
            load_json('../data/curated.json'),
            load_json('relevance_judgments.json'),
            load_json(args.rankings)
        )

        print(json.dumps(results, indent=2))

    else:
        parser.error('Use --self-test or --rankings FILE.')
