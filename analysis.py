# analysis.py
# Independent script to analyze results and generate figures after training.

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
import config


def plot_results(summary):
    """Plots a bar chart comparing the performance of the models."""
    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    strategies = list(summary.keys())
    accuracies = [summary[s]['eval_accuracy'] * 100 for s in strategies]
    f1_scores = [summary[s]['eval_f1'] for s in strategies]

    x = np.arange(len(strategies))
    width = 0.35

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 7))
    rects1 = ax.bar(x - width / 2, accuracies, width, label='Accuracy (%)', color='skyblue')
    rects2 = ax.bar(x + width / 2, [f * 100 for f in f1_scores], width, label='F1 Score (%)', color='salmon')

    ax.set_ylabel('Scores', fontsize=12)
    ax.set_title('Model Performance Comparison: Full vs. LoRA', fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace('_', ' ').title() for s in strategies], fontsize=12)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 105)

    def autolabel(rects, is_f1=False):
        for rect in rects:
            height = rect.get_height()
            label = f'{height / 100:.3f}' if is_f1 else f'{height:.1f}%'
            ax.annotate(label, xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2, is_f1=True)

    fig.tight_layout()
    plt.savefig(f'{config.FIGURES_DIR}/performance_comparison.png', dpi=300)
    print(f"\nPerformance comparison chart saved to '{config.FIGURES_DIR}/performance_comparison.png'")
    plt.show()


def analyze_model_errors(predictions, labels, raw_dataset, model_name, num_examples=10):
    """Performs error analysis for a given model's predictions."""
    pred_labels = np.argmax(predictions, axis=1)

    errors = []
    for idx, (pred, true) in enumerate(zip(pred_labels, labels)):
        if pred != true:
            errors.append({
                'text': raw_dataset[idx]['sentence'][:250],
                'true': true,
                'pred': pred,
            })

    print(f"\n--- Error Analysis for {model_name} ---")
    print(f"Found {len(errors)} errors in the evaluation set.")
    for i, error in enumerate(errors[:num_examples]):
        print(f"\nError Example {i + 1}:")
        print(f"Text: {error['text']}...")
        print(f"True Label: {error['true']}, Predicted Label: {error['pred']}")


def main_analysis():
    print("--- Starting Post-Hoc Analysis ---")

    # --- Load all necessary artifacts ---
    try:
        with open(f"{config.RESULTS_DIR}/experiment_summary.json", "r") as f:
            summary = json.load(f)

        predictions_data = np.load(f"{config.RESULTS_DIR}/predictions.npz")
        raw_eval_dataset = Dataset.from_json(f"{config.RESULTS_DIR}/raw_eval_dataset.json")

    except FileNotFoundError as e:
        print(f"Error: Could not find required result file: {e.filename}")
        print("Please run 'bash run.sh' or 'python main.py' first to generate results.")
        return

    # --- 1. Plot quantitative results ---
    plot_results(summary)

    # --- 2. Perform qualitative error analysis ---
    labels = predictions_data['labels']

    analyze_model_errors(predictions_data['preds_full'], labels, raw_eval_dataset, "Full Fine-tuning")
    analyze_model_errors(predictions_data['preds_lora'], labels, raw_eval_dataset, "LoRA Fine-tuning")


if __name__ == "__main__":
    main_analysis()

