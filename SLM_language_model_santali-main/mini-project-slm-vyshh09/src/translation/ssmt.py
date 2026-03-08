from datasets import load_dataset
from tqdm import tqdm
from nltk.tokenize import word_tokenize, sent_tokenize
import requests
import json

url = "https://ssmt.iiit.ac.in/onemt"

def run_mt_api_with_arguments(text, source, target):
    """Run MT API with arguments."""
    out = {"source_language": source, "target_language": target, "text": text, "mode": "versionvMD"}
    headers = {"Content-type": "application/json", "Accept": "text/plain"}
    try:
        r = requests.post(url, data=json.dumps(out), headers=headers, timeout=30)
        r.raise_for_status()
        json_output = r.json()
        return json_output.get("data", "")
    except Exception as e:
        print(f"MT API error: {e}")
        return ""


# Load dataset
dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")

translated_texts = []
total_tokens = 0
MAX_TOKENS = 300000000

SOURCE_LANG = "eng"
TARGET_LANG = "sat"

for row in tqdm(dataset, desc="Processing dataset"):
    text = row["text"]
    
    if not text:
        continue

    sentences = sent_tokenize(text)
    for sentence in tqdm(sentences, desc="Processing sentences"):
        
        if not sentence.strip():
            continue

        translated_text = run_mt_api_with_arguments(sentence, SOURCE_LANG, TARGET_LANG)
        if not translated_text:
            continue
        num_tokens = len(word_tokenize(translated_text))

        translated_texts.append(translated_text)
        total_tokens += num_tokens

    if total_tokens > MAX_TOKENS:
        break

print(f"Collected {len(translated_texts)} texts with ~{total_tokens:,} tokens.")

save_dict = {
    "translation_details" : {
        "source_language": SOURCE_LANG,
        "target_language": TARGET_LANG,
    },
    "current_language": TARGET_LANG,
    "total_tokens": total_tokens,
    "texts": translated_texts
}

with open(f"{TARGET_LANG}_texts.json", "w") as f:
    json.dump(save_dict, f)