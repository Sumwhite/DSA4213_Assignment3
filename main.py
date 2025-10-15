# main.py
# The main entry point for running the training experiment.

import torch
import json
import os
import numpy as np
from transformers import AutoTokenizer
import config
from data_handler import load_and_prepare_dataset
from trainer_module import execute_training


def main():
    # --- Create results directories if they don't exist ---
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    # --- Step 1: Setup Environment ---
    print("--- Step 1: Setting up environment ---")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Load Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    # --- Step 2: Load and Prepare Data ---
    tokenized_train, tokenized_eval, num_labels, raw_eval_dataset = load_and_prepare_dataset(tokenizer)

    # --- Step 3: Run Full Fine-tuning ---
    results_full, preds_full, labels_full = execute_training(
        'full', device, tokenizer, tokenized_train, tokenized_eval, num_labels
    )

    # --- Step 4: Run LoRA Fine-tuning ---
    results_lora, preds_lora, labels_lora = execute_training(
        'lora', device, tokenizer, tokenized_train, tokenized_eval, num_labels
    )

    # --- Step 5: Save All Artifacts for Analysis ---
    print("\n--- Step 5: Saving all results and predictions for analysis ---")

    # Save summary metrics
    summary = {
        "full_finetuning": results_full,
        "lora_finetuning": results_lora,
    }
    with open(f"{config.RESULTS_DIR}/experiment_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    # Save predictions and labels
    np.savez(
        f"{config.RESULTS_DIR}/predictions.npz",
        preds_full=preds_full,
        preds_lora=preds_lora,
        labels=labels_lora,  # Labels are the same for both
    )

    # Save the raw text of the evaluation dataset
    raw_eval_dataset.to_json(f"{config.RESULTS_DIR}/raw_eval_dataset.json")

    print("\n\n--- Experiment Results Summary ---")
    print(f"Full Fine-tuning Evaluation Results: {results_full}")
    print(f"LoRA Fine-tuning Evaluation Results: {results_lora}")
    print(f"\nExperiment finished! All artifacts saved to '{config.RESULTS_DIR}/'")


if __name__ == "__main__":
    main()

