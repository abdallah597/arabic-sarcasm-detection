# Arabic Sarcasm Detection

Detects sarcasm in Arabic tweets. The notebook compares classic machine learning models, recurrent neural networks and a fine-tuned transformer (MARBERT) on the ArSarcasm-v2 dataset. A small Streamlit app lets you try the baseline model on your own text.

**Author:** Abdallah Sayed

## Dataset

[ArSarcasm-v2](https://github.com/iabufarha/ArSarcasm-v2) (tweets labeled for sarcasm, sentiment and dialect). Please see the dataset repo for its license and citation.

- Training set: 12,548 tweets (12,532 after dropping 16 duplicates; 2,167 sarcastic vs 10,365 not sarcastic)
- Test set: 3,000 tweets (821 sarcastic, 2,179 not sarcastic)

## What the notebook does

1. Loads the data and drops duplicate rows.
2. Cleans Arabic text: removes URLs, mentions, hashtag symbols, diacritics and tatweel, normalizes letters, keeps Arabic characters only.
3. Trains TF-IDF (1-2 grams, 10,000 features) with Logistic Regression, Naive Bayes and Linear SVM.
4. Trains a Simple RNN, an LSTM and a BiLSTM with Attention (Keras).
5. Fine-tunes `UBC-NLP/MARBERT` with a class-weighted loss (3 epochs).
6. Compares the models and does an error analysis.

## Results (test set, sarcasm class)

Numbers below are the ones printed in the notebook.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (TF-IDF) | 0.672 | 0.425 | 0.570 | 0.487 |
| Naive Bayes (TF-IDF) | 0.738 | 0.815 | 0.054 | 0.101 |
| Linear SVM (TF-IDF) | 0.683 | 0.426 | 0.459 | 0.442 |
| Simple RNN | 0.28 | 0.27 | 0.98 | 0.43 |
| BiLSTM + Attention | 0.71 | 0.46 | 0.32 | 0.38 |
| **MARBERT** | **0.74** | **0.52** | **0.75** | **0.61** |

MARBERT is the best model by F1: 615 of 821 sarcastic tweets found, 564 non-sarcastic tweets flagged as sarcastic (770 errors out of 3,000). Sarcasm detection is hard here: dialects, implicit meaning and missing context cause many mistakes. The plain LSTM predicted only the non-sarcastic class on the test set.

## Streamlit app

The app uses the baseline TF-IDF + Logistic Regression model (not MARBERT). On first run it trains the model on the ArSarcasm-v2 training set, downloading `data/training_data.csv` from the dataset repo if it is missing, then caches it.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `arabic_sarcasm_detection.ipynb`: full experiments with outputs
- `app.py`: Streamlit app
- `requirements.txt`: app dependencies (the notebook also uses TensorFlow, transformers, datasets, matplotlib and seaborn)
