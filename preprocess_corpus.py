import os, re, json, time
from datetime import datetime
import requests
from bs4 import BeautifulSoup
import ollama
from youtube_transcript_api import YouTubeTranscriptApi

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

def youtube_id(url):
    """The 11 character video id inside a YouTube link, or None."""
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url or "")
    return m.group(1) if m else None

def fetch_transcript(url):
    video_id = youtube_id(url)
    data = None

    # cache the retrieved transcript so youtube doesn't block my ip
    os.makedirs("cache", exist_ok=True)
    cache = f"cache/{video_id}.json"
    if os.path.exists(cache):
        with open(cache) as f:
            data = json.load(f)

    # if not yet cached:
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id)
        data = [{"text": s.text, "start": s.start} for s in fetched]
        with open(cache, "w") as f:
            json.dump(data, f) 
    except Exception as e:
        print(f"[Error] Could not transcribe {url}: {e}")
    
    if not data:
        return ""
    else:
        return " ".join(snippet["text"] for snippet in data)

def generate_summary(text, title, url):
    if not text:
        return {"summary": "", "keywords": []}
    
    prompt = f"""
    You are a mental health information specialist. 
    Below is the text about mental health scraped from either a webpage or video transcript. 
    Title: {title}
    URL: {url}
    
    1. Write a concise, 500-1000 word plain-language summary based on the text that helps a layperson understand the core topic. Ensure to maintain the original content's meaning.
    2. Extract 5-7 relevant keywords, which you will give me as an array of keywords.

    Text:
    {text}

    Return only a JSON object with keys: "summary" and "keywords".
    Do not include markdown formatting. If your response starts with "Here is...", then it's in the wrong format. 
    Expected response format: {{"summary": "This article explains...", "keywords": ["anxiety", "coping", "therapy"]}}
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

        processed_data = []

        # iterates through our dataset to find the urls
        for _, doc in enumerate(data):
            url = doc.get('url', '')
            type = doc.get('type', '')
            title = doc.get('title', '')

            clean_text = ""

            if type == 'webpage':
                print(f"Scraping {url}...")
                clean_text = fetch_text(url) # scraping function

            if type == 'video':
                print(f"Fetching transcript for {url}")
                clean_text = fetch_transcript(url) # find default youtube transcript

            if not clean_text:
                print(f"No text found for {url}")
                continue
            else:
                print(f"Successfully retrieved: {clean_text}")

            summary = generate_summary(clean_text, title, url) # get longer summary text from LLM

            # output this into a new json file using this structure:
            processed_data.append({
                "id": doc.get('id', _),
                "title": title,
                "source": doc.get('source', ''),
                "type": doc.get('type', 'webpage'),
                "url": url,
                "summary": summary["summary"],
                "keywords": summary["keywords"],
                "category": doc.get('category', '')
            })

            time.sleep(0.5)

        # save to output filepath
        os.makedirs(os.path.dirname(output_json), exist_ok=True)
        with open(output_json, 'w') as f: 
            json.dump(processed_data, f, indent=2)

    except FileNotFoundError:
        print(f"Error: {input_json} does not exist")
        return None


if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    preprocess_corpus("data/curated.json", f"data/scraped/{timestamp}.json")