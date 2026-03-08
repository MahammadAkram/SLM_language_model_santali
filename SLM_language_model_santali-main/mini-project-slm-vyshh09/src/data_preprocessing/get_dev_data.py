from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("ai4bharat/IN22-Gen", split="test")

with open("dev_en.txt", "w", encoding="utf-8") as f_en, open("dev_tel.txt", "w", encoding="utf-8") as f_tel, open("dev_gom.txt", "w", encoding="utf-8") as f_gom:
    for example in ds:
            f_en.write(example["eng_Latn"] + "\n")
            f_tel.write(example["tel_Telu"] + "\n")
            f_gom.write(example["gom_Deva"] + "\n")
