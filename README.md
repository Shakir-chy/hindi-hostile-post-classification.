# Emoji-Aware Hindi Hostile Post Classification

M.Tech thesis project at NIT Silchar (Dept. of CSE), guided by Dr. Ujwala Baruah.

## Overview
Hostile content on social media is a serious problem, and most detection research focuses on English. This project classifies Hindi tweets into five classes: **Abusive, Defamation, Hate, Offensive, and Non-Hostile**. The long-term goal is a hybrid model that uses both text and emoji information.

**Status: In progress.** The classical machine learning baseline is complete. The emoji-aware hybrid model is the next phase.

## Dataset
- 10,008 Hindi tweets across 5 classes
- Cleaned by removing null values and unnecessary text
- Curated with per-class keyword-based filtering rules, leaving 5,122 tweets
- 80:20 hold-out split (4,097 train, 1,025 test)
- [Source of the dataset, with a link. The data is not included in this repository.]

## Methods
- **Features:** character n-grams (3-6) and word n-grams (1-2) with TF-IDF
- **Imbalance handling:** balanced class weights
- **Models:** Logistic Regression, LinearSVC, Naive Bayes, Random Forest
- **Evaluation:** hold-out test, stratified 5-fold cross-validation, paired t-test, accuracy, precision, recall, F1

## Results (5-fold cross-validation)
| Model | CV Accuracy (%) |
|---|---|
| Logistic Regression | 86.24 |
| LinearSVC | 86.12 |
| Random Forest | 85.69 |
| Naive Bayes | 82.25 |

The final baseline model, Logistic Regression, reached **86.24% ± 0.58 accuracy** and **0.848 macro F1**. Defamation was the hardest class (F1 0.787).

*Note: results are on my own curated dataset and are not directly comparable to published results on other datasets.*

## Next Steps
- Emoji-aware feature extraction
- Hybrid deep learning model fusing text and emoji embeddings with trainable multi-head attention

## How to Run
```
pip install -r requirements.txt
python [your_main_file.py]
```

## Tech Stack
Python, Scikit-learn, Pandas, NumPy

## Author
Shakir Hussain Choudhury | [LinkedIn link] | shakirchoudhury2@gmail.com
