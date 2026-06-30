# Cyberbullying Detection — NLP / ML

A multi-class text classification system that detects and categorizes cyberbullying in social media posts using classical machine learning. Built end-to-end: data cleaning, exploratory analysis, feature engineering, class imbalance handling, multi-model benchmarking, and ensemble learning.

## Overview

This project classifies tweets into one of six categories based on the [Cyberbullying Classification dataset](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) (~47K tweets, andrewmvd, Kaggle):

- `age`
- `ethnicity`
- `gender`
- `religion`
- `not_cyberbullying`
- `other_cyberbullying`

**Best model:** Stacking Ensemble (Logistic Regression + Random Forest + Linear SVM, with a Logistic Regression meta-learner)
**Best result:** **84.3% weighted F1-score** on a held-out test set (9,447 tweets)

## Results

| Model | Weighted F1 |
|---|---|
| **Stacking Ensemble** | **0.843** |
| Gradient Boosting | 0.841 |
| Random Forest | 0.830 |
| Logistic Regression (tuned) | 0.829 |
| Linear SVM | 0.818 |
| Multinomial Naive Bayes | 0.738 |

Per-class F1 (best model):

| Class | F1 Score |
|---|---|
| ethnicity | 0.987 |
| age | 0.979 |
| religion | 0.961 |
| gender | 0.868 |
| other_cyberbullying | 0.653 |
| not_cyberbullying | 0.594 |

**Error analysis:** Four of six classes (age, ethnicity, gender, religion) achieve 86–99% F1, showing the model reliably distinguishes well-defined bullying categories. The two weaker classes — `not_cyberbullying` and `other_cyberbullying` — show overlapping language patterns in the underlying dataset, since `other_cyberbullying` functions as a catch-all category that frequently resembles non-bullying text. This is a labeling ambiguity inherent to the dataset rather than a modeling failure, and is visible directly in the confusion matrix below.

![Confusion Matrix](outputs/figures/confusion_matrix_normalized.png)

## Pipeline

1. **Data Cleaning & Preprocessing** (`src/preprocess.py`)
   Lowercasing, URL/mention removal, tokenization, stopword removal, and lemmatization using NLTK.

2. **Exploratory Data Analysis** (`src/eda.py`)
   Class distribution, tweet length analysis, word frequency analysis.

3. **Feature Engineering** (`src/train.py`)
   Combined word-level TF-IDF (1-2 grams, 100K features) and character-level TF-IDF (3-5 grams, 30K features) to capture both vocabulary and sub-word patterns (e.g., misspellings, slang).

4. **Class Imbalance Handling**
   SMOTE (Synthetic Minority Oversampling) applied to the training set after vectorization.

5. **Model Benchmarking**
   Five algorithms trained and compared: Logistic Regression (GridSearchCV-tuned), Random Forest, Linear SVM, Multinomial Naive Bayes, and Gradient Boosting.

6. **Ensemble Learning**
   A Stacking Classifier (Logistic Regression + Random Forest + Linear SVM as base learners, Logistic Regression as meta-learner) outperformed all individual models.

7. **Evaluation** (`src/evaluate.py`)
   Confusion matrices, per-class F1 breakdown, and model comparison visualizations.

## Project Structure

```
cyberbullying-detection/
├── data/
│   ├── cyberbullying_tweets.csv      # raw dataset (not included — see Setup)
│   └── cleaned_tweets.csv            # generated after preprocessing
├── src/
│   ├── preprocess.py                 # text cleaning + lemmatization
│   ├── eda.py                        # exploratory data analysis
│   ├── train.py                      # TF-IDF + SMOTE + model training
│   └── evaluate.py                   # evaluation + confusion matrices
├── outputs/
│   ├── figures/                      # all generated plots
│   └── models/                       # saved trained models (.pkl)
├── requirements.txt
└── README.md
```

## Setup

```bash
# Clone the repo
git clone <your-repo-url>
cd cyberbullying-detection

# Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) and place `cyberbullying_tweets.csv` into the `data/` folder.

## Usage

Run the pipeline in order:

```bash
python src/preprocess.py    # cleans raw data -> data/cleaned_tweets.csv
python src/eda.py           # generates EDA plots -> outputs/figures/
python src/train.py         # trains 5 models + stacking ensemble -> outputs/models/
python src/evaluate.py      # generates evaluation report + confusion matrices
```

## Tech Stack

Python · scikit-learn · NLTK · imbalanced-learn (SMOTE) · pandas · matplotlib · seaborn

## Key Learnings

- Combining word-level and character-level TF-IDF features improved F1 by capturing sub-word patterns that pure word-level vectorization misses.
- A stacking ensemble outperformed both individual models and a simple voting ensemble by learning how to weight base model predictions rather than averaging them.
- SMOTE's contribution was modest here since the raw dataset classes are already fairly balanced (~7,800–8,000 samples each) — its main value was countering the class imbalance introduced after preprocessing dropped some rows.
- Per-class evaluation revealed that aggregate metrics alone (weighted F1) can mask significant performance gaps between classes — the confusion matrix made a dataset labeling issue visible that overall accuracy alone would have hidden.

## Dataset Citation

Wang, J., Fu, K., & Lu, C.T. (2020). *SOSNet: A Graph Convolutional Network Approach to Fine-Grained Cyberbullying Detection*. Proceedings of the 2020 IEEE International Conference on Big Data (IEEE BigData 2020), December 10-13, 2020.