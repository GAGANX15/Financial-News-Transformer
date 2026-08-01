# Financial News Sentiment Analysis using Transformer

A deep learning project that classifies financial news headlines into **Positive**, **Neutral**, or **Negative** sentiment using a custom Transformer-based neural network built with TensorFlow and Keras.

The model was trained on a labeled financial news dataset and demonstrates how Transformer architectures can be applied to NLP sentiment classification without relying on pretrained models such as BERT.

---

## Project Overview

Financial news significantly influences stock market behavior and investor sentiment. Manual analysis of thousands of news articles is inefficient, making automated sentiment classification an important NLP application.

This project implements an end-to-end sentiment classification pipeline that:

- Cleans and preprocesses financial news headlines
- Converts text into numerical sequences
- Learns contextual relationships using a custom Transformer Encoder
- Predicts sentiment among three classes:
  - Positive
  - Neutral
  - Negative

---

## Features

- Custom Transformer Encoder implementation
- Positional Embedding Layer
- TensorFlow TextVectorization layer
- Early Stopping
- Model Checkpointing
- Confusion Matrix
- Accuracy & Loss Curves
- Trained model saved for inference
- Prediction on custom headlines

---

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

---

## Dataset

Dataset used:

Financial PhraseBank

The dataset contains financial news headlines manually labeled as:

- Positive
- Neutral
- Negative

---

## Project Structure

```
Financial-News-Transformer
│
├── data/
│   └── all-data.csv
│
├── graphs/
│   ├── accuracy.png
│   ├── accuracy_curve.png
│   ├── loss.png
│   ├── loss_curve.png
│   └── sentiment_distribution.png
│
├── models/
│   └── best_transformer.keras
│
├── notebooks/
│   └── Financial_Transformer.ipynb
│
├── src/
│
├── requirements.txt
└── README.md
```

---

## Model Architecture

Input

↓

TextVectorization

↓

Positional Embedding

↓

Transformer Encoder

↓

Global Average Pooling

↓

Dense (ReLU)

↓

Dropout

↓

Dense (Softmax)

---

## Model Configuration

| Parameter | Value |
|------------|------:|
| Vocabulary Size | 9952 |
| Sequence Length | 80 |
| Embedding Dimension | 64 |
| Attention Heads | 2 |
| Feed Forward Dimension | 64 |
| Classes | 3 |

---

## Performance

| Metric | Score |
|--------|------:|
| Test Accuracy | **75.72%** |

Training includes:

- EarlyStopping
- ModelCheckpoint
- Validation Accuracy Monitoring

---

## Sample Predictions

Example 1

Headline

```
Apple stock rises after record quarterly earnings.
```

Prediction

```
Positive
Confidence: 75.04%
```

---

Example 2

Headline

```
Tesla shares plunged after reporting heavy losses.
```

Prediction

```
Neutral
Confidence: 84.94%
```

---

## Training Visualizations

The following graphs are generated during training:

- Accuracy Curve
- Loss Curve
- Sentiment Distribution
- Confusion Matrix

---

## Installation

Clone the repository

```bash
git clone https://github.com/GAGANX15/Financial-News-Transformer.git
```

Move into the project

```bash
cd Financial-News-Transformer
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run

Open

```
notebooks/Financial_Transformer.ipynb
```

Run all cells.

---

## Future Improvements

- Fine-tune BERT or FinBERT
- Hyperparameter optimization
- Deploy using Streamlit
- REST API using FastAPI
- Real-time financial news sentiment analysis

---

## Author

**Gagan Singh**

GitHub:
https://github.com/GAGANX15
