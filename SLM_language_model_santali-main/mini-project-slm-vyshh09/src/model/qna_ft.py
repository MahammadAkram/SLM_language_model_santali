import os
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

# ----------------------------------------------------
# 1. Model and Tokenizer
# ----------------------------------------------------
model_name_or_path = "./chcekpoint-171000"  # path to your pre-trained Qwen
output_dir = "./checkpoint-441000"

tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
)

# ----------------------------------------------------
# 2. Dataset Loading (English + Telugu)
# ----------------------------------------------------
print("Loading Indic-RAG dataset (en + te)...")

# load only subsets (adjust counts as needed)
en_dataset = load_dataset("ai4bharat/Indic-Rag-Suite", "en", split="train")
te_dataset = load_dataset("ai4bharat/Indic-Rag-Suite", "te", split="train")
sat_dataset = load_dataset("ai4bharat/Indic-Rag-Suite", "sat",split="train")

# combine and shuffle
combined = concatenate_datasets([en_dataset, te_dataset, sat_dataset]).shuffle(seed=42)
split_dataset = combined.train_test_split(test_size=0.1, seed=42)
train_dataset = split_dataset["train"]
eval_dataset = split_dataset["test"]

print(f"Train samples: {len(train_dataset)}, Validation samples: {len(eval_dataset)}")

# ----------------------------------------------------
# 3. Prompt Formatting
# ----------------------------------------------------
# ------------------ SYSTEM PROMPT ------------------ #
SYSTEM_PROMPT = (
    "You are a helpful and accurate question-answering assistant.\n\n"
    "Context: You are provided with a `question` from the user, and a relevant context passage (`paragraph`) which is optional (so sometimes user may not provide context, then you have to answer from your own knowlede).\n\n"
    "Your task is to generate a concise and correct `answer`, optionally followed by a brief explanation or reasoning.\n\n"
    "Language: Always respond in the same language as the question.\n\n"
    "Answer Style Requirements:\n"
    "- Answer first, in one clear sentence.\n"
    "- If needed, provide a succinct reasoning or explanation — but keep it brief and focused.\n"
    "- Maintain fidelity to the provided `paragraph`; avoid introducing external information not grounded in the context.\n"
    "- Use proper grammar and natural phrasing suitable to the language.\n"
    "- If the paragraph does not contain sufficient information to answer the question, respond with: ‘I’m sorry, I don’t know.’ (translated appropriately).\n\n"
    "Formatting:\n"
    "Answer: <Your concise answer>\n\nExplanation: <Optional brief reasoning, only if needed>"
)

def format_example(example):
    user_text = f"Question: {example['question']}\nContext: {example['paragraph']}"
    if example.get("reasoning"):
        user_text += f"\nReasoning: {example['reasoning']}"
    return {
        "text": f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\n{user_text}\n<|assistant|>\n{example['answer']}"
    }

train_dataset = train_dataset.map(format_example, remove_columns=train_dataset.column_names)
eval_dataset = eval_dataset.map(format_example, remove_columns=eval_dataset.column_names)

# ----------------------------------------------------
# 4. LoRA Configuration
# ----------------------------------------------------
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, peft_config)

# ----------------------------------------------------
# 5. TrainingArguments
# ----------------------------------------------------
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    num_train_epochs=3,
    logging_steps=50,
    save_strategy="steps",
    save_steps=500,
    save_total_limit=2,
    bf16=True if torch.cuda.is_available() else False,
    report_to="wandb",
    run_name="qwen-finetune-indicqa",
)


# ----------------------------------------------------
# 6. Trainer
# ----------------------------------------------------
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=training_args,
    # Remove the `tokenizer` argument from here
)
# ----------------------------------------------------
# 7. Train
# ----------------------------------------------------
trainer.train()

# Save final model to a different directory (change SAVE_DIR as needed)
SAVE_DIR = "./chcekpoint-441000"
os.makedirs(SAVE_DIR, exist_ok=True)

trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

# If using PEFT adapters, also try saving adapter weights
try:
    model.save_pretrained(SAVE_DIR)
except Exception:
    pass