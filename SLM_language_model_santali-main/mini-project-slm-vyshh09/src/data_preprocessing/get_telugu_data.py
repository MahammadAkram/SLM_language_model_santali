from datasets import load_dataset

dataset = load_dataset("ai4bharat/sangraha", data_dir="verified/tel", split="train", streaming=True)

with open("tel.txt", "w", encoding="utf-8") as f:
    for example in dataset:
        f.write(example["text"] + "\n")