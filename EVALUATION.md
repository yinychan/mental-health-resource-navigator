# Retrieval Evaluation

## Evaluation Dataset

We evaluated 25 natural-language queries, with five each for ADHD, autism,
anxiety, depression, and stress and burnout.

The [catalog](data/curated.json) contains 150 resources. The demo at commit
[`91bd0e2`](https://github.com/yinychan/mental-health-resource-navigator/tree/91bd0e2665de28fe16ccbae3bf118f18a928e2ad)
indexed 146 resources as 839 chunks. Resource IDs 47, 48, 59, and 60 were
outside the index. All three methods used the same 146 indexed resources.

## Relevance Judgments

The [judgments](relevance_judgments.json) are AI-assisted with human review.
The scope of human review is unspecified in the results record, and full
human review remains incomplete. The demo run used judgment commit
[`aed1b0a`](https://github.com/yinychan/mental-health-resource-navigator/commit/aed1b0abf8431d7d592c4ef5f6aee022b1fbe767).

Grades are 0 for irrelevant, 1 for partially relevant, and 2 for highly
relevant. Omitted resources receive grade 0.

## Evaluation Protocol

We compared BM25, Dense retrieval with `nomic-embed-text`, and Hybrid
retrieval using reciprocal rank fusion. For each query and method, we
kept the first occurrence of each resource ID within the returned top 10
hits. Precision uses the requested cutoff as its denominator. Recall and
nDCG are calculated against judgments for the 146 indexed resources.

Precision and recall treat grades 1 and 2 as relevant. nDCG uses graded
relevance. We report averages across all 25 queries.

## Demo Results

| Method | Cutoff | Precision | Recall | nDCG |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 3 | 0.7867 | 0.0572 | 0.5680 |
| BM25 | 5 | 0.7600 | 0.0917 | 0.5786 |
| BM25 | 10 | 0.4640 | 0.1103 | 0.4757 |
| Dense | 3 | 0.9333 | 0.0657 | 0.8083 |
| Dense | 5 | 0.8080 | 0.0933 | 0.7633 |
| Dense | 10 | 0.4520 | 0.1037 | 0.6072 |
| Hybrid | 3 | 0.9067 | 0.0663 | 0.7198 |
| Hybrid | 5 | 0.8640 | 0.1046 | 0.7100 |
| Hybrid | 10 | 0.7880 | 0.1888 | 0.6964 |

Hybrid led on all three metrics at cutoff 10. Dense had the highest nDCG
at cutoffs 3 and 5. BM25, Dense, and Hybrid returned an average of 6.64,
4.72, and 10.00 distinct resources after deduplication, respectively.

## Result Files and Verification

The [demo results JSON](evaluation_results/preliminary_results.json) stores
the metrics under `results`, per-query rankings under `resource_rankings`,
and the dataset and commit information needed to identify the run. The
separate `bm25_rankings.json` and `dense_rankings.json` files are from the
earlier preliminary experiment.

Run `python3 evaluation.py --self-test` to check the metric implementation.
To verify the demo scores, use the saved `resource_rankings`, filter the
judgments to the indexed resources, apply `metrics_at_k` to each query,
and average across queries.
