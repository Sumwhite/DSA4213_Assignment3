# data_handler.py
# Handles loading, preprocessing, and tokenizing the dataset.

from datasets import load_dataset
import config


def load_and_prepare_dataset(tokenizer):
    """Loads the dataset, preprocesses, and tokenizes it."""
    print("\n--- Loading and preprocessing dataset ---")

    dataset = load_dataset(config.DATASET_NAME)
    dataset = dataset.rename_column("text", "sentence")

    train_dataset = dataset['train'].shuffle(seed=42).select(range(config.TRAIN_SAMPLES))
    eval_dataset = dataset['test'].shuffle(seed=42).select(range(config.EVAL_SAMPLES))

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(eval_dataset)}")

    def preprocess_function(examples):
        return tokenizer(examples["sentence"], truncation=True, padding=True)

    tokenized_train_dataset = train_dataset.map(preprocess_function, batched=True)
    tokenized_eval_dataset = eval_dataset.map(preprocess_function, batched=True)

    num_labels = train_dataset.features['label'].num_classes
    print(f"Number of labels: {num_labels}")

    # Return the raw evaluation dataset as well for error analysis
    return tokenized_train_dataset, tokenized_eval_dataset, num_labels, eval_dataset

