# Mental Health Resource Navigator

## Project Overview

The Mental Health Resource Navigator is an information retrieval system designed to help users find relevant and reliable mental health resources through natural language search.

Instead of needing to rely on specific clinical terminology or keywords, users can describe their concerns or questions in their own words. The system then retrieves relevant articles, guides, and videos from a curated list of mental health resources.

The project compares three information retrieval approaches:
- BM25 (keyword-based retrieval)
- Dense retrieval (semantic search)
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)

Our objective is to evaluate how effectively each retrieval method identifies relevant resources and determine whether combining keyword-based and semantic search improves retrieval performance.

## Dataset

The dataset consists of 150 manually curated mental health resources across five categories:
- ADHD
- Autism
- Anxiety
- Depression
- Stress & Burnout

Resources were collected from reputable organizations, healthcare institutions, and educational sources.

Each resource contains the following metadata:

| Field | Description |
| --- | --- |
| `id` | Unique resource identifier |
| `title` | Resource title |
| `source` | Publishing organization |
| `type` | Resource format |
| `url` | Link to the original resource |
| `description` | Summary of the resource |
| `tags` | Relevant keywords and topics |
| `category` | Mental health category |

Following preprocessing and the removal of unavailable resources, the finalized corpus contains 146 resources.

## Data Preprocessing

The preprocessing pipeline enriches the manually curated dataset by extracting text from webpages and retrieving transcripts from YouTube videos. This provides more detailed searchable content beyond the original resource descriptions.

### Webpage Extraction

We use Trafilatura to retrieve webpages and extract their text content from HTML.

If a webpage cannot be successfully scraped or returns blocked content, the original description is used as a fallback. Resources that return a 404 status code are excluded from the finalized corpus.

### Video Transcription

For YouTube videos, we use the `youtube-transcript-api` library to retrieve existing transcripts.

If a transcript cannot be retrieved, the Gemini API is used as a fallback to generate a timestamped transcript.

Retrieved transcripts are stored locally in the `cache/` directory to avoid repeated API requests. Individual transcript segments are combined into a single text representation for retrieval.

### Finalized Corpus

Resources without usable text are excluded from the processed dataset. The preprocessing pipeline preserves the resource metadata needed for retrieval and stores the extracted text in a new field called `raw_content`.

- Input: `data/curated.json`
- Output: `data/processed/clean_data_merged.json`
- Original corpus size: 150 resources
- Finalized corpus size: 146 resources

Implementation: `preprocess_corpus.py`

### Installation

#### Required packages
Run: 
```pip install -r requirements-preprocess.txt```

### Running the Preprocessing Pipeline

If Gemini is needed for video transcription, configure your Gemini API key as an environment variable:

```bash
export GEMINI_API_KEY="your-api-key"
```

Run the preprocessing script from the project root:

```bash
python preprocess_corpus.py
```

The finalized dataset is already included in the repository, so users do not need to rerun preprocessing to use the retrieval system.

## Retrieval Implementation

The system implements three retrieval methods using the same finalized corpus of 146 mental health resources.

### Data Loading

The data loader (`retrieval/data_loader.py`) combines metadata from `data/curated.json` with processed content from `data/processed/clean_data_merged.json` by matching resource IDs.

The searchable text for each resource combines its title, category, tags, and processed content. Resources removed during preprocessing are excluded from the retrieval corpus.

### BM25 Retrieval

BM25 serves as our keyword-based retrieval baseline and our implementation uses the `rank-bm25` library.

The searchable text is converted to lowercase and tokenized using regular expressions. The resources are ranked based on term frequency, inverse document frequency, and document length normalization.

We use the following parameters:

- k1 = 1.5
- b = 0.75

BM25 is useful for queries containing specific keywords but may struggle when users describe their concerns using different terminology.

Implementation: `retrieval/bm25.py`

### Dense Retrieval

Dense retrieval captures semantic similarities between user queries and resources using the `nomic-embed-text` embedding model through Ollama.

Each resource is represented as a 768-dimensional vector. The user's query is converted into an embedding using the same model.

Both document and query embeddings are normalized, and cosine similarity is used to rank resources.

Unlike BM25, dense retrieval can identify relevant resources even when the query and resource do not share exact keywords.

Implementation: `retrieval/dense_retrieval.py`

### Hybrid Retrieval

Hybrid retrieval combines BM25 and dense retrieval using Reciprocal Rank Fusion (RRF).

The system requests at least 20 candidates from each retrieval method (or more if top_k is greater than 20) and combines their rankings using the following formula:

$$
RRF(d) = \sum_{r \in R(d)} \frac{1}{k + r}
$$

Where:

- d is a resource
- R(d) contains the ranking positions of the resource
- r is the resource's rank in a retrieval method
- k is a smoothing constant set to 60

Both retrieval methods are weighted equally. Resources appearing higher in both rankings receive higher combined scores.

Implementation: `retrieval/hybrid_retrieval.py`

## Backend Implementation

### Search API

The backend is implemented using FastAPI in `api.py`.

The `/search` endpoint accepts the following parameters:

| Parameter | Description | Default |
| --- | --- | --- |
| `query` | Natural language search query | Required |
| `top_k` | Number of results to retrieve | 5 |
| `retrieval` | Retrieval method: bm25, dense, or hybrid | `bm25` |

The API retrieves relevant content and returns a generated answer along with supporting resources, including their titles, sources, URLs, content previews, and retrieval scores.

Retrievers are cached after initialization so that they do not have to be rebuilt for every query.

### Content Chunking

The processed resource content is divided into smaller chunks of up to 1,200 characters before being passed to the retrieval system in the search API.

Chunking allows the system to retrieve more focused passages rather than relying exclusively on entire documents. The standalone retrieval modules can also be run at the resource level.

Implementation: `utils/chunking.py`

### Retrieval-Augmented Generation (RAG)

The application uses the retrieved content as evidence for generating an answer to the user's query.

We use the `llama3.2:3b` language model through Ollama to generate responses grounded in the retrieved resources.

The model is instructed to:

- Answer the user's specific question using retrieved evidence
- Cite factual claims using resource IDs
- Avoid summarizing unrelated information
- Acknowledge when the retrieved evidence is insufficient
- Provide general information rather than diagnosis or treatment advice

The generated response is returned alongside the supporting resources, allowing users to access the original sources.

The language model uses a temperature of 0.1 and a generation limit of 400 tokens.

## Installation and Setup

### Prerequisites

- Python
- pip
- Ollama

### Clone the Repo

```bash
git clone https://github.com/yinychan/mental-health-resource-navigator.git
cd mental-health-resource-navigator
```

Install Ollama from https://ollama.com/download.

Ensure Ollama is running before starting the application. If it is not already running, start it in a separate terminal using:

```bash
ollama serve
```

The main dependencies are:

| Package | Purpose |
| --- | --- |
| `numpy` | Vector operations and similarity calculations |
| `ollama` | Local embedding and language model integration |
| `rank-bm25` | Keyword-based retrieval |
| `fastapi` | Backend search API |

The optional preprocessing dependencies are:

| Package | Purpose |
| --- | --- |
| `google-genai` | Gemini-based video transcription fallback |
| `trafilatura` | Webpage text extraction |
| `youtube-transcript-api` | YouTube transcript retrieval |

## Search

### Search API

#### Required packages
Run (for macOS/Linux): 
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
Install and prepare Ollama
```
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

#### Run FastAPI
Start FastAPI to access ```/search``` endpoint:
```
.venv/bin/python -m uvicorn api:app --reload
```

Then open ```http://127.0.0.1:8000/docs``` to test the API.
- Click on the green "/search" dropdown
- Click "Try it out"
- Enter your query. ```top_k``` and ```retrieval``` params are optional
- Click "Execute"
- Scroll down to responses

## Interface

Drag ```index.html``` into a new browser tab. After starting the ```/search``` endpoint, you can run this app locally.

At the bottom of ```index.html```, check that ```const searchURL = "http://127.0.0.1:8000/search"``` is the correct endpoint URL for you.

## Running the Retrieval Modules

Each retrieval method can also be run independently from the command line without using the web interface.

Make sure the required dependencies are installed and Ollama is running before testing dense and hybrid retrieval.

### Data Loader

```bash
python -m retrieval.data_loader
```

This displays the total number of resources in the corpus and a sample resource with its searchable text.

### BM25 Retrieval

```bash
python -m retrieval.bm25
```

### Dense Retrieval

```bash
python -m retrieval.dense_retrieval
```

### Hybrid Retrieval

```bash
python -m retrieval.hybrid_retrieval
```

Each retrieval module uses the same example query for comparison:

```
How to manage ADHD as an adult
```

The top five ranked resources are displayed along with their titles, categories, retrieval scores, and URLs.

The query and the number of results returned can be modified within each retrieval file.

Retrieval scores are not directly comparable across the three methods because each method uses a different scoring function.

## Retrieval Evaluation

The following evaluation documentation describes the original 150-resource dataset and initial evaluation setup. The preliminary results and subsequent progress are noted below.

### Evaluation Dataset

The evaluation dataset contains 25 natural-language queries,
with five queries for each of the following categories:

- ADHD
- Autism
- Anxiety
- Depression
- Stress & Burnout

The resource corpus currently contains 150 curated resources.

### Files

- `evaluation_queries.json`: Evaluation queries
- `relevance_judgments.json`: Draft relevance judgments
- `evaluation.py`: Retrieval evaluation metrics

### Relevance Judgments

We use three relevance levels:

- 0: Not relevant
- 1: Partially relevant
- 2: Highly relevant

Resources not listed in a completed judgment are treated as
non-relevant.

The initial relevance judgments are AI-assisted drafts based
on resource titles, descriptions, and tags. Human review is
required before formal evaluation.

The `reviewed` field should only be set to true after
human review is completed.

### Evaluation Metrics

The evaluation module calculates:

- Precision@K
- Recall@K
- nDCG@K

The default K values are 3, 5, and 10.

For Precision and Recall, relevance scores of 1 and 2
are both considered relevant. nDCG uses graded relevance.

Metrics are averaged across all evaluation queries.

### Running Tests

Run the metric self-test:

    python evaluation.py --self-test

### Evaluating Retrieval Methods

Each retrieval method should produce a JSON file mapping
query IDs to ranked resource IDs.

Example format:

    {
      "1": [19, 26, 20, 27, 29, 24, 18, 22, 30, 25],
      "2": [19, 10, 18, 20, 27, 15, 2, 21, 22, 30]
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

### Current Status (Initial Evaluation)

- Evaluation queries completed
- AI-assisted draft relevance judgments completed
- Evaluation metrics implemented
- Metric self-tests passed
- Synthetic integration test passed
- Human relevance review pending
- Retrieval system integration pending
- Actual retrieval comparison pending

Synthetic test results are not actual retrieval
performance results.

### Preliminary Evaluation Results

The initial evaluation of BM25 and dense retrieval was conducted using the original corpus of 150 resources and AI-assisted relevance judgments.

The results at K=5 were:

| Metric | BM25 | Dense Retrieval |
| --- | ---: | ---: |
| Precision@5 | 0.4240 | 0.7520 |
| Recall@5 | 0.1564 | 0.2631 |
| nDCG@5 | 0.3692 | 0.7513 |

Dense retrieval performed better than BM25 across all nine evaluation metrics in the preliminary experiments.

These results suggest that semantic retrieval may be better suited for natural language queries, where users may describe their concerns using different terminology than what appears in the resources.

These results are preliminary and do not reflect the finalized corpus of 146 resources or the chunk-based search API.

## Limitations and Future Work

One of the main limitations of our project is the size of the dataset. Given the time constraints, we decided to focus on five mental health categories rather than trying to cover a larger range of topics. Expanding the dataset would allow us to provide more resources for each category and support a wider range of user queries.

There were also some challenges with extracting text from webpages. Some websites blocked scraping requests, so we had to rely on the manually entered descriptions for those resources. These descriptions may not contain as much information as the full articles.

Another limitation is that the initial relevance judgments were AI-assisted. While this helped us evaluate the retrieval methods within our time constraints, manually reviewing the judgments would help us better assess whether the retrieved resources are actually relevant to the user's query.

Dense and hybrid retrieval also require embeddings to be generated through Ollama. This can increase the initialization time, particularly if we expand the dataset to include more resources.

Since the application retrieves chunks of resources, multiple results may come from the same resource. In the future, we could explore different ways to combine scores across chunks and reduce repeated results.

Although the generated responses are based on retrieved resources, the language model may still produce incomplete or inaccurate information. The application is intended to help users find reliable mental health resources and is not a substitute for professional advice.

Given more time, we would like to:

- Expand the dataset to include more resources and mental health categories
- Experiment with different embedding models
- Explore different retrieval parameters and weighting strategies for hybrid retrieval
- Incorporate a reranker to determine whether it improves retrieval performance
- Improve the efficiency of embedding generation and storage
- Evaluate the quality and accuracy of the generated responses in addition to the retrieval results

## Team Contributions

All three team members helped collect and curate the mental health resources and contributed to the planning and development of the project.

### Anushka Gami
- Implemented the data loader to combine the curated dataset with the preprocessed data
- Implemented BM25, dense semantic retrieval using Ollama, and hybrid retrieval using RRF
- Tested the three retrieval methods and updated the data loader to work with the finalized dataset
- Put together the project documentation

### Baobao Li
- Created the evaluation queries and relevance judgments
- Implemented the evaluation metrics (Precision, Recall, and nDCG)
- Ran experiments to compare the performance of the retrieval methods
- Documented the evaluation process and results

### Yin Yin Chan
- Developed the preprocessing script to extract text from webpages and retrieve video transcripts
- Cleaned the data and put together the finalized corpus
- Implemented content chunking, the search API, and the RAG summarizer
- Built the web interface and tied the different components of the project together
- Worked on making the application accessible online