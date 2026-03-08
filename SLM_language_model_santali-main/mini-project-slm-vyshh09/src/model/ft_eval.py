import argparse
import json
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForCausalLM
from rouge import Rouge
from tqdm import tqdm

def main():
    """
    Main function to run the evaluation.
    """
    # --------------------
    # Argument Parsing
    # --------------------
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned language model.")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the fine-tuned model directory."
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
    print(f"Loading fine-tuned model from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval() # Set model to evaluation mode

    # --------------------
    # Load and Prepare Test Data
    # --------------------
    print(f"Loading test data from: {args.data_path}")
    with open(args.data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # If the test data is already separated, load it directly.
    # Otherwise, perform the same split as in training.
    if "instruction" in data[0] and "output" in data[0]:
         # Assumes the file is already the test set
        test_pairs = [{"input": entry["instruction"], "output": entry["output"]} for entry in data]
    else: # Fallback to splitting if it's the full dataset
        original_pairs = [{"input": entry["instruction"], "output": entry["output"]} for entry in data]
        _, test_pairs = train_test_split(original_pairs, test_size=0.1, random_state=42)


    # --------------------
    # Evaluation Loop
    # --------------------
    rouge = Rouge()
    predictions = []
    references = []
    exact_matches = 0

    print("Starting evaluation...")
    for item in tqdm(test_pairs, desc="Evaluating Test Set"):
        instruction = item["input"]
        reference = item["output"]
        references.append(reference)

        prompt = f"### Instruction:\n{instruction}\n\n### Response:"
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # --------------------
        # --- FIX IS HERE ---
        # The Qwen model does not use 'token_type_ids', so we remove it.
        if "token_type_ids" in inputs:
            del inputs["token_type_ids"]
        # --------------------

        with torch.no_grad():
            output_tokens = model.generate(
                **inputs,
                max_new_tokens=256,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                repetition_penalty=1.15,
                temperature=0.7,
                do_sample=True,
                top_p=0.95,
                top_k=50,
            )

        generated_text = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
        generated_response = generated_text.split("### Response:")[-1].strip()
        predictions.append(generated_response)

        if generated_response.strip().lower() == reference.strip().lower():
            exact_matches += 1

    # --------------------
    # Calculate and Print Results
    # --------------------
    try:
        scores = rouge.get_scores(predictions, references, avg=True)
    except ValueError:
        scores = {}
        print("Warning: ROUGE calculation failed. Check for empty predictions.")

    exact_match_accuracy = (exact_matches / len(test_pairs)) * 100

    print("\n--- Evaluation Results ---")
    print(f"Exact Match Accuracy: {exact_match_accuracy:.2f}%")
    if scores:
        print("ROUGE Scores:")
        for metric, values in scores.items():
            print(f"  {metric}:")
            for score_type, value in values.items():
                print(f"    - {score_type}: {value:.4f}")

    # --------------------
    # Qualitative Analysis
    # --------------------
    print("\n--- Qualitative Analysis (First 3 Samples) ---")
    for i in range(min(3, len(test_pairs))):
        print(f"\n--- Example {i+1} ---")
        print(f"Instruction:\n{test_pairs[i]['input']}")
        print(f"\nReference:\n{references[i]}")
        print(f"\nPrediction:\n{predictions[i]}")

if __name__ == "__main__":
    main()
