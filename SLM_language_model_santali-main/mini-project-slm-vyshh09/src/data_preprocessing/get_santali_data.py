from datasets import load_dataset
from tqdm import tqdm
import os
import io

OUTPATH = "final_santali.txt"
ENC = "utf-8"

# Local files to add
local_files = [
    "../Dataset/sat.txt",
    "../Dataset/sat_Olck.devtest",
    "../Dataset/sat(1).txt",
    "../Dataset/train.sat_Olck",
    "../Dataset/cleaned_santali.txt",
    "../Dataset/shard-0 (1).txt",
    "../Dataset/shard-1.txt"
]

with io.open(OUTPATH, "w", encoding=ENC) as f:

    # ---------- local files ----------
    for p in local_files:
        if not os.path.exists(p):
            print(f"Skipping missing local file: {p}")
            continue
        print(f"Appending local file: {p}")
        with io.open(p, "r", encoding=ENC, errors="ignore") as lf:
            for line in lf:
                line = line.rstrip("\n")
                if line:
                    f.write(line + "\n")

    # ---------- ai4bharat/sangraha ----------
    dataset = load_dataset("ai4bharat/sangraha", split="train", data_dir="verified/sat", streaming=True)
    for example in tqdm(dataset, desc="ai4bharat/sangraha"):
        for k in ("text", "sat", "translation", "tgt", "source"):
            if k in example:
                f.write(str(example[k]) + "\n")
                break

    # ---------- ai4bharat/Indic-Rag-Suite ----------
    # load base repo, not ".../sat"
    dataset = load_dataset("ai4bharat/Indic-Rag-Suite", "sat" ,split="train", streaming=True)
    for example in tqdm(dataset, desc="ai4bharat/Indic-Rag-Suite"):
        cols = ["question", "answer", "reasoning", "title"]
        parts = []
        for c in cols:
            if c in example and example[c]:
                parts.append(str(example[c]))
        if parts:
            f.write(" ||| ".join(parts) + "\n")

    # ---------- google/smol (smolsent__en_sat) ----------
    dataset = load_dataset("google/smol", name="smolsent__en_sat", split="train", streaming=True)
    for example in tqdm(dataset, desc="google/smol/smolsent__en_sat"):
        if "trg" in example:
            f.write(str(example["trg"]) + "\n")

    # ---------- sarvamai/tatoeba-indic (sat) ----------
    dataset = load_dataset("sarvamai/tatoeba-indic", name="sat", split="test", streaming=True)
    for example in tqdm(dataset, desc="sarvamai/tatoeba-indic/sat"):
        if "tgt" in example:
            f.write(str(example["tgt"]) + "\n")

    # ---------- wikimedia/wikipedia ----------
    dataset = load_dataset("wikimedia/wikipedia", name="20231101.sat", split="train", streaming=True)
    for example in tqdm(dataset, desc="wikimedia/wikipedia/20231101.sat"):
        if "text" in example:
            f.write(str(example["text"]) + "\n")
        elif "content" in example:
            f.write(str(example["content"]) + "\n")

    # ---------- HuggingFaceFW/fineweb-2 ----------
    try:
        dataset = load_dataset("HuggingFaceFW/fineweb-2", name="sat_Olck", split="test", streaming=True)
    except Exception:
        dataset = load_dataset("HuggingFaceFW/fineweb-2", split="test", streaming=True)

    for example in tqdm(dataset, desc="HuggingFaceFW/fineweb-2"):
        if "text" in example:
            f.write(str(example["text"]) + "\n")

    # ---------- openlanguagedata/flores_plus ----------
    dataset = load_dataset("openlanguagedata/flores_plus", name="sat_Olck", split="dev", streaming=True)
    for example in tqdm(dataset, desc="openlanguagedata/flores_plus/sat_Olck"):
        if "text" in example:
            f.write(str(example["text"]) + "\n")

    dataset = load_dataset("openlanguagedata/flores_plus", name="sat_Olck", split="devtest", streaming=True)
    for example in tqdm(dataset, desc="openlanguagedata/flores_plus/sat_Olck"):
        if "text" in example:
            f.write(str(example["text"]) + "\n")

    # ---------- HPLT/HPLT2.0_cleaned ----------
    try:
        dataset = load_dataset("HPLT/HPLT2.0_cleaned", name="sat_Olck", split="train", streaming=True)
    except Exception:
        dataset = load_dataset("HPLT/HPLT2.0_cleaned", split="train", streaming=True)

    for example in tqdm(dataset, desc="HPLT/HPLT2.0_cleaned/sat_Olck"):
        if "text" in example:
            f.write(str(example["text"]) + "\n")

print(f"Finished writing merged output to {OUTPATH}")
