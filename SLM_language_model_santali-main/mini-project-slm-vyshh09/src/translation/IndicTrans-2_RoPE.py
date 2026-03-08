import torch
import warnings
from IndicTransToolkit.processor import IndicProcessor
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from nltk.tokenize import sent_tokenize, word_tokenize
from datasets import load_dataset
from tqdm import tqdm
import itertools

warnings.filterwarnings("ignore")
model_name = "prajdabre/rotary-indictrans2-en-indic-dist-200M"
device = "cuda" if torch.cuda.is_available() else "cpu"

start_index = 0
dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)

dataset = itertools.islice(dataset, start_index, None)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    trust_remote_code=True,
).to(device)

ip = IndicProcessor(inference=True)
BATCH_SIZE = 24

MAX_TOKENS = 50000000
total_tokens = 0

pbar = tqdm(total=MAX_TOKENS, unit="tok", desc="Translating")
for article in dataset:
    article_sentences = sent_tokenize(article["text"])

    for i in range(0, len(article_sentences), BATCH_SIZE):
        sentences = article_sentences[i:i + BATCH_SIZE]

        try:
            batch = ip.preprocess_batch(sentences, src_lang="eng_Latn", tgt_lang="gom_Deva")

            batch = tokenizer(
                batch, padding="longest", truncation=True, max_length=2048, return_tensors="pt"
            ).to(device)

            with torch.inference_mode():
                outputs = model.generate(
                    **batch,
                    num_beams=10,
                    length_penalty=1.5,
                    repetition_penalty=2.0,
                    num_return_sequences=1,
                    max_new_tokens=2048,
                    early_stopping=True
                )

            outputs = tokenizer.batch_decode(
                outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True
            )

            outputs = ip.postprocess_batch(outputs, lang="sat_Olck")

            with open("/home2/vivekhruday05/wikipedia_sat_sentences_1.txt", "a", encoding="utf-8") as f_out:
                for sent in outputs:
                    curr_sent_tokens = len(word_tokenize(sent))
                    total_tokens += curr_sent_tokens
                    f_out.write(sent + "\n")
                    pbar.update(curr_sent_tokens)

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"[Warning] Skipping batch due to OOM on {device}")
                torch.cuda.empty_cache()
            else:
                print(f"[Error] Skipping batch due to unexpected error: {e}")
            continue  # skip this batch and move on

    if total_tokens >= MAX_TOKENS:
        break
