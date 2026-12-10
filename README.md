# Mental Health Resource Navigator

## Corpus

### Installation
#### Required packages
Run: 
```
pip install -r requirements-preprocess.txt
```

### Preprocess
We have manually curated a list of resources (mix of YouTube urls and webpages) in /data/curated.json. We need to extract their full documents or transcripts, leave out any 404 links, and merge with fallback descriptions. 
```
python preprocess_corpus.py
```

### Postprocess
We don't want to send the entire document as-is to our retrievals, we need to split them into chunks (sentence length) for better quality responses. This process will chunk the full corpus, create embeddings, and store those embeddings.
```
python postprocess_corpus.py
```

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
- Enter your query. ```top_k``` and ```retrieval``` params are optional.
- Click "Execute"
- Scroll down to responses

## Interface
Drag ```index.html``` into a new browser tab. After starting the ```/search``` endpoint, you can run this app locally.

At the bottom of ```index.html```, check that ```const searchURL = "http://127.0.0.1:8000/search"``` is the correct endpoint URL for you.