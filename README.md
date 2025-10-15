# **Fine-tuning DistilBERT for Text Classification**

This project implements and compares two fine-tuning strategies for the DistilBERT model on a sentiment analysis task: **Full Fine-tuning** and **LoRA (Low-Rank Adaptation)**.

The goal is to analyze the trade-offs between model performance and computational efficiency. The experiment is conducted on the IMDB movie review dataset.

## **Project Structure**

.  
├── main.py               \# Main script to run the training workflows  
├── analysis.py           \# Script for post-hoc analysis and visualization  
├── config.py             \# Central configuration file for all parameters  
├── data\_handler.py       \# Module for data loading and preprocessing  
├── trainer\_module.py     \# Module encapsulating the training logic  
├── utils.py              \# Utility functions (e.g., metrics computation)  
├── run.sh                \# A simple entry point to reproduce experiments  
├── requirements.txt      \# Project dependencies  
├── Assignment3_report.pdf            \# The final experiment report in PDF format  
├── figures/              \# Directory for generated charts and figures  
│   └── performance\_comparison.png  
└── results/              \# Directory for model checkpoints and results  
    ├── full\_finetuning/  
    └── lora\_finetuning/

## **Setup and Installation**

This project was developed and tested on an Apple Silicon (M3) machine. The following instructions assume you have a conda environment manager.

### **1\. Clone the Repository**

git clone \[https://github.com/Sumwhite/DSA4213\_Assignment3.git\](https://github.com/Sumwhite/DSA4213\_Assignment3.git)  
cd DSA4213\_Assignment3

### **2\. Create and Activate Conda Environment**

It is highly recommended to use a dedicated virtual environment to avoid dependency conflicts.

\# Create a new conda environment with Python 3.12  
conda create \-n myenv python=3.12

\# Activate the environment  
conda activate myenv

### **3\. Install Dependencies**

Install all required Python packages using the requirements.txt file.

pip install \-r requirements.txt

## **How to Reproduce Experiments**

The experiment is divided into two main stages: **Training** and **Analysis**. You can easily reproduce the entire workflow using the provided shell script.

### **Manual Execution**

Alternatively, you can run the scripts manually.

#### **Step 1: Run Training**

Execute the main.py script to train the models. This is the most time-consuming step.

python main.py

This will train both the full fine-tuning and LoRA models. Upon completion, it will save the model checkpoints and a experiment\_results.json file in the results/ directory.

#### **Step 2: Run Analysis**

After the training is complete, execute the analysis.py script. This script reads the saved results and performs the analysis.

python analysis.py

This will:

1. Print the detailed error case analysis for both models to the console.  
2. Generate and save a performance comparison bar chart named performance\_comparison.png to the figures/ directory.

### **Another Method: Using run.sh**

This is the simplest way to reproduce the results. The run.sh script serves as the simple entry point required by the assignment. It will execute the training script and then the analysis script in sequence.

From the project's root directory, simply run:

bash run.sh

This command will:

1. Execute python main.py to start the training of both fine-tuning strategies. All terminal output will be saved to training\_log.txt.  
2. After training is complete, it will execute python analysis.py to generate the error analysis and performance comparison chart.


## **Results Summary**

The experiment demonstrates a clear trade-off between performance and efficiency.

* **Full Fine-tuning** achieved a higher accuracy of **89.0%**.  
* **LoRA Fine-tuning** achieved a competitive accuracy of **85.1%** while training only **1.09%** of the parameters and reducing training time by **40.4%**.

For a detailed breakdown and discussion, please refer to the report.pdf file.