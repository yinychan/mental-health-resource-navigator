import os, re, json, time
from datetime import datetime
from youtube_transcript_api import YouTubeTranscriptApi
from trafilatura import baseline
from trafilatura.downloads import fetch_response
from trafilatura.settings import use_config

TRAFILATURA_CONFIG = use_config()
TRAFILATURA_CONFIG.set(
    "DEFAULT",
    "USER_AGENTS",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
)
GEMINI_MODEL = "gemini-3.5-flash-lite"   
# current model names: https://ai.google.dev/gemini-api/docs/models
# free:
# gemini-4-hydrogen
# gemini-3.8-flash
# gemini-3.6-flash
# gemini-3.5-flash-lite
# gemini-3.1-flash-lite

def fetch_text(url):
    if not url.startswith(('http://', 'https://')):
        return ""

    try:
        response = fetch_response(url, decode=True, config=TRAFILATURA_CONFIG)

        if response is None:
            print(f"FETCH_FAILED url={url!r} response=None")
            return "", 204

        headers = response.headers or {}
        body = response.html or ""

        print(
            f"FETCH_RESPONSE url={url!r} "
            f"status={response.status} "
            f"content_type={headers.get('content-type')!r} "
        )

        if response.status != 200 or not body:
            return "", response.status

        _, clean_text, _ = baseline(body)
        return clean_text or "", response.status
    except Exception as e:
        print(f"[Error] Could not fetch {url}: {e}")
        return ""

def parse_json(text):
    """Read JSON from a model reply, ignoring code fences or extra words around it."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]|\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise

def gemini_video(url, json_output=False, high_res=False):
    # Adapted from MP3
    from google import genai
    from google.genai import types, errors

    prompt = (
        "Transcribe every spoken word in this video {url} verbatim with start times. "
        "Turn the video's speech into text with times in the format: "
        '[{"text": "Welcome to the lecture.", "start": 0.0}]. '
        "Do NOT include a summary, speaker labels unless spoken, or descriptions of visuals."
    )

    settings = {"temperature": 0}
    if json_output:
        settings["response_mime_type"] = "application/json"
    if high_res:
        settings["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_HIGH
    contents = types.Content(role="user", parts=[types.Part(file_data=types.FileData(file_uri=url)),
                                                 types.Part(text=prompt)])
    for var in ("SSL_CERT_FILE", "SSL_CERT_DIR"): #fix for SSL conda error
        val = os.environ.get(var)
        if val and not os.path.exists(val):
            os.environ.pop(var, None)
    client = genai.Client()   # reads GEMINI_API_KEY from the environment
    for attempt in range(4):
        try:
            text = ""
            for chunk in client.models.generate_content_stream(
                    model=GEMINI_MODEL, contents=contents, config=types.GenerateContentConfig(**settings)):
                text += chunk.text or ""
            if json_output:
                return parse_json(text)
            else:
                return text
        except errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < 3:
                print(f"Gemini is busy ({e.code}); trying again in 30 s...")
                time.sleep(30)
            else:
                raise

def youtube_id(url):
    """The 11 character video id inside a YouTube link, or None."""
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url or "")
    return m.group(1) if m else None

def fetch_transcript(url):
    video_id = youtube_id(url)
    data = None
    
    if not video_id:
        print(f"Not a YouTube URL: {url}")
        return ""

    # cache the retrieved transcript so youtube doesn't block my ip
    os.makedirs("cache", exist_ok=True)
    cache = f"cache/{video_id}.json"

    if os.path.exists(cache):
        with open(cache) as f:
            data = json.load(f)

    else:
        # if not yet cached:
        try:
            fetched = YouTubeTranscriptApi().fetch(video_id)
        except Exception as yt_e:
            print(f"[Error] Could not transcribe {url}: {yt_e}")
            try:
                data = gemini_video(url, json_output=True)
                if (
                    not isinstance(data, list)
                    or not data
                    or not all(
                        isinstance(item, dict) and isinstance(item.get("text"), str)
                        for item in data
                    )
                ):
                    raise ValueError("Gemini returned an invalid transcript structure")
            except Exception as gemini_e:
                print(f"[Error] Gemini fallback failed {url}: {gemini_e}")
                return ""
        else:
            data = [{"text": s.text, "start": s.start} for s in fetched]

        with open(cache, "w") as f:
            json.dump(data, f) 
    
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
                clean_text, status = fetch_text(url) # scraping function

                is_incapsula_block = ( # catching blocked content from apa.org
                    "request unsuccessful" in clean_text.casefold()
                    and "incapsula incident id" in clean_text.casefold()
                )

                if not clean_text or is_incapsula_block:
                    clean_text = doc.get('description', '')

                if status == 404:
                    continue

            if type == 'video':
                print(f"Fetching transcript for {url}")
                clean_text = fetch_transcript(url) # find default youtube transcript

            if not clean_text:
                print(f"No text found for {url}")
                continue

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

        # save to output filepath
        os.makedirs(os.path.dirname(output_json), exist_ok=True)
        with open(output_json, 'w') as f: 
            json.dump(processed_data, f, indent=2)

    except FileNotFoundError:
        print(f"Error: {input_json} does not exist")
        return None

if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    preprocess_corpus("data/curated.json", f"data/processed/clean_data_merged.json")