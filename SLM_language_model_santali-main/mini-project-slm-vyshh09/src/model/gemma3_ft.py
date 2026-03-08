import argparse
import json
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

def main():
    """
    Main function to run the fine-tuning process.
    """
    # --------------------
    # Argument Parsing
    # --------------------
    parser = argparse.ArgumentParser(description="Fine-tune a language model on a custom dataset.")
    parser.add_argument(
        "--model_path", 
        type=str, 
        required=True, 
        help="Path to the pretrained model or model identifier from Hugging Face."
    )
    parser.add_argument(
        "--data_path", 
        type=str, 
        required=True, 
        help="Path to the JSON dataset file."
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        required=True, 
        help="Directory to save the fine-tuned model."
    )
    args = parser.parse_args()

    # --------------------
    # Load model + tokenizer
    # --------------------
    print(f"Loading model and tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto",
        #torch_dtype=torch.float16,
    )

    # --------------------
    # Configure Tokenizer (Best Practice)
    # --------------------
    if tokenizer.pad_token is None:
        print("Tokenizer does not have a pad token. Adding a new one.")
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(len(tokenizer))
    
    # --------------------
    # Load and Format Data (Reverted to Manual String Formatting)
    # --------------------
    print(f"Loading and formatting data from: {args.data_path}")
    with open(args.data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Revert to the original f-string format
    formatted_data = []
    for entry in data:
        formatted_text = f"### Instruction:\n{entry['instruction']}\n\n### Response:\n{entry['output']}"
        # Add EOS token to signal the end of a sequence
        formatted_data.append(formatted_text + tokenizer.eos_token)
    
    # Split data into training and validation sets
    train_texts, _ = train_test_split(formatted_data, test_size=0.1, random_state=42)
    train_dataset = Dataset.from_dict({'text': train_texts})
    
    # --------------------
    # Tokenization
    # --------------------
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=1024,
        )
    
    tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # --------------------
    # Training Arguments
    # --------------------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        weight_decay=0.01,
        save_strategy="epoch",
        logging_steps=10,
        fp16=True,
        seed=42,
        report_to="none",
    )

    # --------------------
    # Initialize and Run Trainer
    # --------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        data_collator=data_collator,
    )

    print("Starting fine-tuning...")
    trainer.train()

    # --------------------
    # Save Final Model
    # --------------------
    print("Fine-tuning complete. Saving the final model.")
    trainer.save_model(args.output_dir+"_final")
    tokenizer.save_pretrained(args.output_dir+"_final")
    print(f"Model saved to '{args.output_dir}_final'")

if __name__ == "__main__":
    main()
