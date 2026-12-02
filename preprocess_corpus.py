import json
from datetime import datetime
import requests
from bs4 import BeautifulSoup
import ollama

def fetch_text(url):
    if not url.startswith(('http://', 'https://')):
        return ""

    try:
        # look like a browser to prevent websites from blocking us
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'html.parser')
        
        if soup.body:
            soup = soup.body

        # strip these html tags from soup
        for tag in soup(['script', 'style', 'header', 'footer', 'nav', 'img', 'a', 'button', 'svg', 'aside']):
            tag.decompose()

        # this is good enough for now, 
        # we can further clean the content if needed
        clean_text = soup.get_text(separator=' ', strip=True)

        return clean_text

    except Exception as e:
        print(f"[Error] Could not fetch {url}: {e}")
        return ""

def generate_summary(text, title, url):
    if not text:
        return {"summary": "", "keywords": []}
    
    prompt = f"""
    You are a mental health information specialist. 
    Below is the text of an article about mental health scraped from its webpage. 
    Title: {title}
    URL: {url}
    
    1. Write a concise, 2-3 sentence plain-language summary that helps a layperson understand the core topic.
    2. Extract 5-7 relevant keywords, which you will give me as an array of keywords.

    Text:
    {text}

    Return only a JSON object with keys: "summary" and "keywords".
    Example: {{"summary": "This article explains...", "keywords": ["anxiety", "coping", "therapy"]}}
    Do not include markdown formatting.
    """
    try:
        response = ollama.chat(
            model="llama3.2:latest",
            messages=[
                {"role": "user", "content":prompt},
            ],
        )
        return json.loads(response["message"]["content"])
    except Exception as e:
        print(f"Error for {url}: {e}")
        return {"summary": "", "keywords": []}
    
def preprocess_corpus(input_json, output_json):

    try: 
        # take the given input file (should be our curated dataset)
        with open(input_json, 'r') as f:
            data = json.load(f)
        
        print(f"Found {len(data)} documents in {input_json}")

        # iterates through our dataset to find the urls
        for _, doc in enumerate(data):
            url = doc.get('url', '')
            type = doc.get('type', '')
            title = doc.get('title', '')

            if type == 'webpage':
                print(f"Scraping {url}...")

                clean_text = fetch_text(url) # scraping function

                if not clean_text:
                    print(f"No text found for {url}")
                    continue

                summary = generate_summary(clean_text, title, url) # get longer summary text from LLM

                print(summary)
                # TODO output this into a new json file using this structure:
                # {
                #     "id": doc.get('url', _),
                #     "title": title,
                #     "source": doc.get('source', ''),
                #     "type": doc.get('type', 'webpage'),
                #     "url": url,
                #     "summary": summary["summary"],
                #     "keywords": summary["keywords"],
                #     "category": doc.get('category', '')
                # }

        return data
    
    except FileNotFoundError:
        print(f"Error: {input_json} does not exist")
        return None


if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    preprocess_corpus("data/curated.json", f"data/scraped/{timestamp}.json")