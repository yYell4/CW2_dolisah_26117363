# CW2 – Sentiment Analysis of Video Game Reviews ⭐

**CIS3417 Intelligent Systems · Coursework 2 (2026–27)** · Di'light Uzoamaka Sarah Olisah (26117363)

An intelligent recommendation system that classifies Amazon video game reviews as **positive (1)** or
**negative (0)**. It compares a sentiment lexicon (original and improved), Multinomial Naïve Bayes, a
Linear SVM, Logistic Regression and two ensembles (soft voting and stacking), and identifies the best
algorithm for the task.

## What is in this folder

| File or folder | What it is |
|---|---|
| `CW2_Sentiment_Analysis.ipynb` | The notebook with every experiment, already run, with its outputs |
| `app.py` | The Streamlit app: a dashboard of the results, and a page to try the system on any review |
| `sentiment_core.py` | Shared code used by the app: data loading, the lexicon classifier, feature views and models |
| `ontology.py` | The small game ontology and the WordNet synonym helpers |
| `reviews_Video_Games_training.csv`, `reviews_Video_Games_test.csv` | The provided data: 4,999 reviews each, stored as counts of 2,000 words |
| `Games_senti_lexicon.tsv` | The provided gaming sentiment lexicon |
| `results/figures`, `results/tables` | Figures and tables saved by the notebook (the app reads the tables) |
| `requirements.txt` | The Python packages needed |
| `.streamlit/config.toml` | The app's colour theme |

## How to run it
Requires Python 3.11 or newer. Open a terminal in this folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Run the notebook:** open `CW2_Sentiment_Analysis.ipynb` in VS Code or Jupyter, select the `.venv`
kernel and choose *Run All*. The first run downloads WordNet (internet needed). The results are saved
in `results/`.

**Run the app:**

```bash
streamlit run app.py
```

It opens in the browser at http://localhost:8501. The app has two pages:

* **📊 Dashboard:** charts about the dataset and how it was handled, then each algorithm with its
  process, settings, parameter curve, scores and confusion matrix. *Try other settings* lets the user
  retrain any algorithm with another feature view and parameter value.
* **✍️ Try it:** write any review, choose the model, see the prediction with a star rating and the words
  that decided it, then confirm whether it was right. Every check is saved to `feedback_log.csv`.

## Reproducibility
All random steps use a fixed seed (42), so the notebook gives the same results on every run.
Every choice is made on the training set only (cross-validation); the test set is used for the final
evaluation.
