from datasets import load_dataset
from tqdm import tqdm

ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)

with open("en.txt", "w", encoding="utf-8") as f:
    for item in tqdm(ds):
        f.write(item["text"] + "\n")