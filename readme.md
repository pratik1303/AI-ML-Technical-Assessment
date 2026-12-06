# AI/ML Technical Assessment

This repository contains my solutions to three technical assignments covering Machine Learning, Deep Learning, Computer Vision, and Generative AI.

Each assignment is organized into a separate directory with its implementation, documentation, experiments, and evaluation results.

## Assignment Overview

### 01. Credit Card Fraud Detection

**Directory:** `01-Credit-Card-Fraud-Detection/`

Developed a machine learning pipeline to identify potentially fraudulent credit card transactions using transaction attributes and historical transaction behaviour.

**Key components:**
- Exploratory Data Analysis and feature engineering
- Handling class imbalance
- Logistic Regression and XGBoost model comparison
- Threshold optimization and cost-sensitive evaluation
- Model evaluation using Precision, Recall, F1-score, PR-AUC and ROC-AUC

**Main deliverable:** Jupyter Notebook containing the complete implementation, experiments, and results.

### 02. CNN-Based Image Classification

**Directory:** `02-CNN-Image-Classification/`

Developed an image classification pipeline for recognizing six natural scene categories using the Intel Natural Scenes dataset.

**Key components:**
- Image preprocessing and augmentation
- Custom CNN architecture using PyTorch
- MobileNetV2 transfer learning
- Model comparison and class-wise evaluation
- Grad-CAM visualizations and model interpretability
- Robustness evaluation under different image transformations

**Main deliverable:** Jupyter Notebook containing the complete implementation, experiments, visualizations, and conclusions.

### 03. Multi-Document RAG Assistant

**Directory:** `03-Multi-Document-RAG-Assistant/`

Developed an interactive application that allows users to upload multiple PDF documents and ask questions using natural language.

**Key components:**
- Multi-PDF ingestion and page-level metadata extraction
- Text chunking and local embedding generation
- Hybrid retrieval using FAISS and BM25
- Fiscal-year-aware filtering and Reciprocal Rank Fusion (RRF)
- Contextual query rewriting for follow-up questions
- Gemini-powered answer generation with source citations
- Unanswerable question handling
- Streamlit interface and evaluation framework

**Main deliverable:** A functional Streamlit application with implementation details, evaluation results, and screenshots.

## Execution Environment

- **Assignment 1 – Credit Card Fraud Detection:** Developed and executed using Google Colab.
- **Assignment 2 – Image Classification:** Developed and trained using Google Colab with NVIDIA Tesla T4 GPU acceleration.
- **Assignment 3 – Multi-Document RAG Assistant:** Developed using a local Python environment, with Gemini API integration for query rewriting and answer generation.

## Repository Structure

```text
AI-ML-Technical-Assessment/
│
├── README.md
│
├── 01-Credit-Card-Fraud-Detection/
│   ├── README.md
│   └── fraud_detection.ipynb
│
├── 02-CNN-Image-Classification/
│   ├── README.md
│   └── image_classification.ipynb
│
└── 03-Multi-Document-RAG-Assistant/
    ├── README.md
    ├── app.py
    ├── ingest.py
    ├── rag_pipeline.py
    ├── vector_store.py
    ├── preprocessing.py
    ├── evaluation.py
    ├── ground_truth.csv
    ├── requirements.txt
    ├── .env.example
    ├── .gitignore
    ├── data/
    │   ├── msft_fy2021.pdf
    │   ├── msft_fy2022.pdf
    │   ├── msft_fy2023.pdf
    │   ├── msft_fy2024.pdf
    │   └── msft_fy2025.pdf
    └── screenshots/
        ├── cited_answer.png
        ├── followup_comparison.png
        └── unanswerable_refusal.png
```

## Navigation

Each assignment directory contains its own README with further details about the problem statement, methodology, implementation, results, and execution instructions.

Please refer to the respective assignment directories for the complete solutions.