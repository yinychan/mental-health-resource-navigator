import os, re, json, time
from datetime import datetime
from trafilatura import fetch_url, baseline
from youtube_transcript_api import YouTubeTranscriptApi

def fetch_text(url):
    if not url.startswith(('http://', 'https://')):
        return ""

    try:
        downloaded = fetch_url(url)
        _, clean_text, _ = baseline(downloaded) # tuple output: postbody, clean_text, len_text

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
    else:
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

            # output this into a new json file using this structure:
            processed_data.append({
                "id": doc.get('id', _),
                "title": title,
                "source": doc.get('source', ''),
                "url": url,
                "category": doc.get('category', ''),
                "type": type,
                "raw_content": clean_text,
                "tags": doc.get('tags', [])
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
    preprocess_corpus("data/curated.json", f"data/processed/clean_data_{timestamp}.json")