import argparse
import json
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from rouge import Rouge
from tqdm import tqdm

# --- EXACT SYSTEM PROMPT FROM TRAINING SCRIPT ---
# Using the same prompt is critical for getting a reliable evaluation.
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


def main():
    """
    Main function to run the evaluation for the PEFT fine-tuned Q&A model.
    """
    # --------------------
    # Argument Parsing
    # --------------------
    parser = argparse.ArgumentParser(description="Evaluate a PEFT fine-tuned language model for Q&A.")
    parser.add_argument(
        "--base_model_path",
        type=str,
        required=True,
        help="Path to the base pre-trained model directory (e.g., './chcekpoint-171000')."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the PEFT adapter directory (e.g., './checkpoint-441000')."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the JSON dataset file for evaluation."
    )
    args = parser.parse_args()

    # --------------------
    # Load Model and Tokenizer
    # --------------------
    print(f"Loading tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model from: {args.base_model_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    print(f"Loading PEFT adapter from: {args.model_path}")
    model = PeftModel.from_pretrained(base_model, args.model_path)
    model.eval() # Set model to evaluation mode

    # --------------------
    # Load and Prepare Test Data
    # --------------------
    print(f"Loading test data from: {args.data_path}")
    # We assume the data_path points to a JSON file or a dataset that can be loaded.
    # For this example, we will load the test split from the original dataset.
    # In a real scenario, you might load from a dedicated test JSON file.
    
    # Example of loading the test split from the source
    en_dataset = load_dataset("ai4bharat/Indic-Rag-Suite", "en", split="test")
    te_dataset = load_dataset("ai4bharat/Indic-Rag-Suite", "te", split="test")
    sat_dataset = load_dataset("ai4bharat/Indic-Rag-Suite", "sat", split="test")
    test_dataset = concatenate_datasets([en_dataset, te_dataset, sat_dataset])

    # To use a local JSON file instead, uncomment the following lines:
    # with open(args.data_path, 'r', encoding='utf-8') as f:
    #     test_dataset = json.load(f)

    # --------------------
    # Evaluation Loop
    # --------------------
    rouge = Rouge()
    predictions = []
    references = []
    exact_matches = 0

    print("Starting evaluation...")
    for item in tqdm(test_dataset, desc="Evaluating Test Set"):
        question = item["question"]
        context = item["paragraph"]
        reference_answer = item["answer"]
        references.append(reference_answer)

        # Construct the prompt exactly as in training
        user_text = f"Question: {question}\nContext: {context}"
        prompt = f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\n{user_text}\n<|assistant|>\n"
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_tokens = model.generate(
                **inputs,
                max_new_tokens=256,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                repetition_penalty=1.1,
                temperature=0.1, # Use a lower temperature for more deterministic answers
                do_sample=False, # Disable sampling for evaluation
            )

        generated_text = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
        # Parse the generated text to get only the assistant's response
        generated_response = generated_text.split("<|assistant|>")[-1].strip()
        predictions.append(generated_response)

        # Simple exact match check (case-insensitive and ignoring whitespace)
        if generated_response.strip().lower() == reference_answer.strip().lower():
            exact_matches += 1

    # --------------------
    # Calculate and Print Results
    # --------------------
    try:
        # Filter out empty predictions which cause ROUGE to fail
        filtered_preds = [p if p else " " for p in predictions]
        filtered_refs = [r if r else " " for r in references]
        scores = rouge.get_scores(filtered_preds, filtered_refs, avg=True)
    except ValueError as e:
        scores = {}
        print(f"Warning: ROUGE calculation failed. Error: {e}")

    exact_match_accuracy = (exact_matches / len(test_dataset)) * 100

    print("\n--- ✅ Evaluation Results ---")
    print(f"**Exact Match Accuracy**: {exact_match_accuracy:.2f}%")
    if scores:
        print("\n**ROUGE Scores**:")
        for metric, values in scores.items():
            print(f"  - **{metric.upper()}**: F1: {values['f']:.4f}, Precision: {values['p']:.4f}, Recall: {values['r']:.4f}")

    # --------------------
    # Qualitative Analysis
    # --------------------
    print("\n--- 🧐 Qualitative Analysis (First 3 Samples) ---")
    for i in range(min(3, len(test_dataset))):
        print(f"\n--- Example {i+1} ---")
        print(f"**Question**: {test_dataset[i]['question']}")
        print(f"**Context**: {test_dataset[i]['paragraph'][:200]}...") # Truncate context for readability
        print(f"\n**Reference Answer**:\n{references[i]}")
        print(f"\n**Generated Answer**:\n{predictions[i]}")
        print("-" * 20)

if __name__ == "__main__":
    main()