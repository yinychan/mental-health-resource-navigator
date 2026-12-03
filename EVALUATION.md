# Retrieval Evaluation

## Evaluation Dataset

The evaluation dataset contains 25 natural-language queries,
with five queries for each of the following categories:

- ADHD
- Autism
- Anxiety
- Depression
- Stress & Burnout

The resource corpus currently contains 150 curated resources.

## Files

- `evaluation_queries.json`: Evaluation queries.
- `relevance_judgments.json`: Draft relevance judgments.
- `evaluation.py`: Retrieval evaluation metrics.

## Relevance Judgments

We use three relevance levels:

- 0: Not relevant.
- 1: Partially relevant.
- 2: Highly relevant.

Resources not listed in a completed judgment are treated as
non-relevant.

The initial relevance judgments are AI-assisted drafts based
on resource titles, descriptions, and tags. Human review is
required before formal evaluation.

The `reviewed` field should only be set to true after
human review is completed.

## Evaluation Metrics

The evaluation module calculates:

- Precision@K
- Recall@K
- nDCG@K

The default K values are 3, 5, and 10.

For Precision and Recall, relevance scores of 1 and 2
are both considered relevant. nDCG uses graded relevance.

Metrics are averaged across all evaluation queries.

## Running Tests

Run the metric self-test:

    python evaluation.py --self-test

## Evaluating Retrieval Methods

Each retrieval method should produce a JSON file mapping
query IDs to ranked resource IDs.

Example format:

    {
      "1": [19, 26, 20, 27, 29, 24, 18, 22, 30, 25],
      "2": [19, 10, 18, 20, 27, 15, 2, 21, 22, 25]
    }

This example is illustrative only.

The actual rankings file must contain all 25 query IDs,
with at least 10 unique ranked resource IDs per query.

After relevance judgments have been reviewed, run:

    python evaluation.py --rankings bm25_rankings.json

Other retrieval methods can be evaluated using the same
command with their corresponding ranking files.

All methods should use the same corpus, queries,
relevance judgments, and evaluation settings.

## Current Status

- Evaluation queries completed.
- AI-assisted draft relevance judgments completed.
- Evaluation metrics implemented.
- Metric self-tests passed.
- Synthetic integration test passed.
- Human relevance review pending.
- Retrieval system integration pending.
- Actual retrieval comparison pending.

Synthetic test results are not actual retrieval
performance results.
