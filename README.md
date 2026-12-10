# Mental Health Resource Navigator

## Project Overview

The Mental Health Resource Navigator is an information retrieval system designed to help users find relevant and reliable mental health resources through natural language search.

Instead of needing to rely on specific clinical terminology or keywords, users can describe their concerns or questions in their own words. The system then retrieves relevant articles, guides, and videos from a curated list of mental health resources.

The project compares three information retrieval approaches:
- BM25 (keyword-based retrieval)
- Dense retrieval (semantic search)
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)

Our objective is to evaluate how effectively each retrieval method identifies relevant resources and determine whether combining keyword-based and semantic search improves retrieval performance.

## Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Retrieval Implementation](#retrieval-implementation)
- [Backend Implementation](#backend-implementation)
- [Installation and Setup](#installation-and-setup)
- [Search](#search)
- [Interface](#interface)
- [Running the Retrieval Modules](#running-the-retrieval-modules)
- [Retrieval Evaluation](#retrieval-evaluation)
- [Demo](#demo)
- [Limitations and Future Work](#limitations-and-future-work)
- [Team Contributions](#team-contributions)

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

```bash
pip install -r requirements-preprocess.txt
```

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

### Postprocessing

Rather than passing entire documents to the retrieval methods, we split the content into smaller chunks based on sentence boundaries. This allows us to retrieve more relevant passages and generate more focused responses.

The postprocessing script splits the finalized corpus into chunks, generates embeddings using Ollama's `nomic-embed-text` model, and stores the embeddings along with their corresponding metadata.

After installing the main dependencies and preparing Ollama, run the postprocessing script from the project root:

```bash
python postprocess_corpus.py
```

The embeddings and metadata are stored in `data/search_index/` and are already included in the repository, so users do not need to rerun postprocessing to use the application.

Implementation: `postprocess_corpus.py`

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

In the search API, each indexed chunk is represented by a 768-dimensional embedding. The user's query is embedded with the same model. The standalone retrieval module can also encode whole resources.

The corpus embeddings are generated during postprocessing and stored in `data/search_index/`, so they do not need to be regenerated each time the application starts.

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

The processed resource content is divided into smaller chunks of up to 1,200 characters during postprocessing.

Chunking allows the system to retrieve more focused passages rather than relying exclusively on entire documents. The chunks and their embeddings are prepared ahead of time and stored in `data/search_index/` for use by the search API.

The standalone retrieval modules can also be run at the resource level.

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

The finalized corpus, chunk embeddings, and corresponding metadata are already included in the repository. Preprocessing and postprocessing are not required to run the application locally.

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

Start FastAPI to access `/search` endpoint:

```
.venv/bin/python -m uvicorn api:app --reload
```

Then open `http://127.0.0.1:8000/docs` to test the API.

- Click on the green "/search" dropdown
- Click "Try it out"
- Enter your query. `top_k` and `retrieval` params are optional
- Click "Execute"
- Scroll down to responses

## Interface

Drag `index.html` into a new browser tab. After starting the `/search` endpoint, you can run this app locally.

At the bottom of `index.html`, check that `const searchURL = "http://127.0.0.1:8000/search"` is the correct endpoint URL for you.

Enter a natural-language question or select a suggested query. Use the controls above the search box to switch between **BM25**, **Dense**, and **Hybrid**, and request **Top 5**, **Top 10**, or **Top 20** results. The page shows a generated answer and links to the original sources in the References section. References are deduplicated by resource ID, so the list may contain fewer entries than the requested cutoff.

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

### Evaluation Dataset

We evaluated 25 natural-language queries, with five each for ADHD, autism, anxiety, depression, and stress and burnout.

The [catalog](data/curated.json) contains 150 resources. The demo at commit [`91bd0e2`](https://github.com/yinychan/mental-health-resource-navigator/tree/91bd0e2665de28fe16ccbae3bf118f18a928e2ad) indexed 146 resources as 839 chunks. Resource IDs 47, 48, 59, and 60 were outside the index. All three methods used the same 146 indexed resources.

### Relevance Judgments

The [judgments](https://github.com/yinychan/mental-health-resource-navigator/blob/aed1b0abf8431d7d592c4ef5f6aee022b1fbe767/relevance_judgments.json) are AI-assisted with human review. The scope of human review is unspecified in the results record, and full human review remains incomplete. The demo run used judgment commit [`aed1b0a`](https://github.com/yinychan/mental-health-resource-navigator/commit/aed1b0abf8431d7d592c4ef5f6aee022b1fbe767).

Grades are 0 for irrelevant, 1 for partially relevant, and 2 for highly relevant. Omitted resources receive grade 0.

### Evaluation Protocol

We compared BM25, Dense retrieval with `nomic-embed-text`, and Hybrid retrieval using reciprocal rank fusion. For each query and method, we kept the first occurrence of each resource ID within the returned top 10 hits. Precision uses the requested cutoff as its denominator. Recall and nDCG are calculated against judgments for the 146 indexed resources.

Precision and recall treat grades 1 and 2 as relevant. nDCG uses graded relevance. We report averages across all 25 queries.

### Demo Results

| Method | Cutoff | Precision | Recall | nDCG |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 3 | 0.7867 | 0.0572 | 0.5680 |
| BM25 | 5 | 0.7600 | 0.0917 | 0.5786 |
| BM25 | 10 | 0.4640 | 0.1103 | 0.4757 |
| Dense | 3 | **0.9333** | 0.0657 | **0.8083** |
| Dense | 5 | 0.8080 | 0.0933 | **0.7633** |
| Dense | 10 | 0.4520 | 0.1037 | 0.6072 |
| Hybrid | 3 | 0.9067 | **0.0663** | 0.7198 |
| Hybrid | 5 | **0.8640** | **0.1046** | 0.7100 |
| Hybrid | 10 | **0.7880** | **0.1888** | **0.6964** |

Hybrid led on all three metrics at cutoff 10. Dense had the highest nDCG at cutoffs 3 and 5. BM25, Dense, and Hybrid returned an average of 6.64, 4.72, and 10.00 distinct resources after deduplication, respectively.

### Result Files and Verification

The [demo results JSON](https://github.com/yinychan/mental-health-resource-navigator/blob/4156d7512d5df8f0b45f4d48dfea67576c78d8c7/evaluation_results/preliminary_results.json) stores the metrics under `results`, per-query rankings under `resource_rankings`, and the dataset and commit information needed to identify the run. The separate `bm25_rankings.json` and `dense_rankings.json` files are from the earlier preliminary experiment.

Run `python3 evaluation.py --self-test` from the evaluation branch to check the metric implementation. To verify the demo scores, use the saved `resource_rankings`, filter the judgments to the indexed resources, apply `metrics_at_k` to each query, and average across queries.

## Demo

A working demo can be accessed online. 

(Note: over a VPS CPU, queries take about a minute to respond because it is running Ollama)

- Interface: https://yinychan.github.io/mental-health-resource-navigator/
- API test: https://rag-api.madebyyin.com/docs
    - Click on the green "/search" bar
    - Click "Try it out" button
    - Enter your request body

## Limitations and Future Work

One of the main limitations of our project is the size of the dataset. Given the time constraints, we decided to focus on five mental health categories rather than trying to cover a larger range of topics. Expanding the dataset would allow us to provide more resources for each category and support a wider range of user queries.

There were also some challenges with extracting text from webpages. Some websites blocked scraping requests, so we had to rely on the manually entered descriptions for those resources. These descriptions may not contain as much information as the full articles.

The relevance judgments were AI-assisted with human review, and full review remains incomplete. Completing that review would give us more confidence in the retrieval metrics.

Generating embeddings can be time-consuming, particularly if we expand the dataset to include more resources. To reduce initialization time, we generate and store the corpus embeddings ahead of time. The search index will need to be updated whenever changes are made to the corpus.

Since the application retrieves chunks of resources, multiple results may come from the same resource. In the future, we could explore different ways to combine scores across chunks and reduce repeated results.

Although the generated responses are based on retrieved resources, the language model may still produce incomplete or inaccurate information. The application is intended to help users find reliable mental health resources and is not a substitute for professional advice.

Given more time, we would like to:

- Expand the dataset to include more resources and mental health categories
- Experiment with different embedding models
- Explore different retrieval parameters and weighting strategies for hybrid retrieval
- Incorporate a reranker to determine whether it improves retrieval performance
- Improve the efficiency of embedding generation and index updates as the dataset grows
- Evaluate the quality and accuracy of the generated responses in addition to the retrieval results
- Experiment with optimization through caching repeated searches and streaming answer generation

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
- Ran experiments to compare the performance of the three retrieval methods
- Documented the evaluation process and results

### Yin Yin Chan

- Developed the preprocessing script to extract text from webpages and retrieve video transcripts
- Cleaned the data and put together the finalized corpus
- Implemented postprocessing to generate and store chunk embeddings and metadata
- Implemented content chunking, the search API, and the RAG summarizer
- Built the web interface and tied the different components of the project together
- Worked on making the application accessible online
