#!/bin/bash

echo "======================================================"
echo "Starting the model fine-tuning experiment..."
echo "======================================================"

mkdir -p results
python main.py 2>&1 | tee results/training_log.txt

echo "======================================================"
echo "Training complete. Full log saved to results/training_log.txt"
echo "You can now run 'python analysis.py' to generate analysis and figures."
echo "======================================================"

