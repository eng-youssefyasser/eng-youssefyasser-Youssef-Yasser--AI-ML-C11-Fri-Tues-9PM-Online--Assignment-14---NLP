# TweetSense AI 🐦
### COVID-19 Sentiment Analysis Using LSTM and DistilBERT

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)
![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-red?logo=pytorch)
![NLP](https://img.shields.io/badge/Domain-NLP-purple)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview

**TweetSense AI** is a Natural Language Processing (NLP) project that analyzes COVID-19 related tweets and classifies their sentiment into three categories:

- 🔴 Negative
- 🟡 Neutral
- 🟢 Positive

The project implements two deep learning approaches, LSTM and DistilBERT, and compares their performance on the same test dataset.

## 🎯 Project Objectives

- Understand and preprocess real-world text data.
- Perform Exploratory Data Analysis (EDA).
- Build an LSTM-based sentiment classification model.
- Fine-tune a pretrained DistilBERT model.
- Evaluate and compare both models.
- Save trained models for future inference.

## 📂 Dataset

The project uses the **COVID-19 NLP Text Classification Dataset** from Kaggle.

Original dataset: 41,157 tweets.

The original five sentiment labels were simplified into three classes:

| Original Labels | Final Label |
|---|---|
| Extremely Negative, Negative | Negative |
| Neutral | Neutral |
| Positive, Extremely Positive | Positive |

## ⚙️ Project Workflow

1. Data loading and exploration.
2. Data cleaning and preprocessing.
3. Sentiment label mapping and encoding.
4. Stratified train-test splitting.
5. Text tokenization and sequence preparation.
6. LSTM model development and training.
7. DistilBERT fine-tuning.
8. Model evaluation and comparison.
9. Confusion matrix visualization.
10. Saving trained models and tokenizers.

## 🧠 Models Implemented

### 1. LSTM

A deep learning model built using TensorFlow and Keras.

- Embedding Layer
- LSTM Layer
- Dropout
- Dense layers
- Softmax output for three sentiment classes

### 2. DistilBERT

A pretrained Transformer model fine-tuned for three-class sentiment classification.

- Pretrained `distilbert-base-uncased`
- Maximum sequence length: 96
- Training epochs: 2
- Training sample: 8,000 tweets
- Dynamic padding and mixed-precision training

**Training Note:** Due to GPU memory limitations, DistilBERT was trained on a stratified sample of 8,000 tweets. LSTM was trained on the full training split. Both models were evaluated on the same test set of 8,232 tweets.

## 📊 Results

| Evaluation Metric | LSTM | DistilBERT |
|---|---:|---:|
| Accuracy | 83.69% | 77.65% |
| Precision | 83.64% | 77.53% |
| Recall | 83.69% | 77.65% |
| F1-score | 83.62% | 77.41% |

### Results Discussion

LSTM achieved the highest test accuracy in this experiment.

The difference in performance should be considered alongside the different training sample sizes. DistilBERT was trained on 8,000 tweets, while LSTM used the full training split.

## 💾 Saved Models

The project saves the trained models and their required supporting files:

- `lstm_model.keras` – Trained LSTM model.
- `keras_tokenizer.pkl` – LSTM tokenizer.
- `label_encoder.pkl` – Sentiment label encoder.
- `sequence_config.json` – LSTM sequence configuration.
- `bert_sentiment_model/` – Fine-tuned DistilBERT model and tokenizer.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- NLTK
- Scikit-learn
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- Kaggle GPU Environment

## 🚀 Future Improvements

- Train DistilBERT on the complete training dataset using a more powerful GPU.
- Experiment with other Transformer models.
- Improve Neutral sentiment classification.
- Build an interactive web application for real-time sentiment prediction.

## 👥 Authors

**ENG:Youssef Yasser**

## 📌 Final Note

This project demonstrates the practical application of NLP and Deep Learning techniques to real-world social media text classification, while comparing recurrent and Transformer-based architectures.