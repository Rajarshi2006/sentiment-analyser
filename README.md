# Sentiment Analyser

A 3-class Sentiment Analysis web application (`negative`, `neutral`, `positive`) powered by a fine-tuned **DistilBERT** model running **100% client-side in the browser** via **Transformers.js** and **ONNX Runtime WebAssembly**.

- **Live App:** https://sentiment-analyser-peach.vercel.app
- **Model (ONNX + PyTorch):** https://huggingface.co/Rishi12032006/Sentiment-Distillbert
- **Training notebook:** [`notebooks/training.ipynb`](notebooks/training.ipynb) ([Open in Colab](https://colab.research.google.com/github/Rajarshi2006/sentiment-analyser/blob/main/notebooks/training.ipynb))
- **Dataset:** [Twitter Tweets Sentiment Dataset (Kaggle)](https://www.kaggle.com/datasets/yasserh/twitter-tweets-sentiment-dataset), 27,481 tweets

---

## Results

Evaluated on a held-out test set of 2,748 tweets (stratified 80/10/10 split, seed 42). All models use the same split.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| **DistilBERT (fine-tuned)** | **0.7948** | **0.7979** |
| Logistic Regression (TF-IDF) | 0.6907 | 0.6915 |
| Linear SVM (TF-IDF) | 0.6783 | 0.6805 |
| Naive Bayes (TF-IDF) | 0.6434 | 0.6388 |

DistilBERT per-class F1: negative 0.80, neutral 0.76, positive 0.84. Neutral is the hardest class. Numbers come from a single training run, so expect small variation between runs. The full code and outputs are in the [training notebook](notebooks/training.ipynb).

---

## Architecture

- **Frontend (`frontend/`):** React 19, Vite 8, Tailwind CSS v4, `@huggingface/transformers` (`dtype: "q8"`).
- **Model:** Fine-tuned `DistilBertForSequenceClassification` exported to INT8 quantized ONNX (`onnx/model_quantized.onnx`, `64.25 MB`) and cached in the visitor's browser after the first prediction.
- **Hosting:** Static deployment on Vercel (zero backend servers, zero cold starts, zero API quotas).

---

## Project Structure

```text
├── frontend/                   # React + Vite + Transformers.js web app
│   ├── public/
│   │   └── favicon.svg
│   ├── src/
│   │   ├── App.jsx             # UI, in-browser ONNX pipeline, Analytics & History
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   ├── vercel.json             # Vite build + SPA rewrite config
│   └── vite.config.js
├── notebooks/
│   └── training.ipynb          # Baselines + DistilBERT fine-tuning and evaluation
├── backend/                    # Optional local FastAPI + PyTorch reference
│   ├── main.py
│   ├── requirements.txt
│   └── verify_model.py
├── sentiment-distilbert-final/ # Local PyTorch weights backup (gitignored)
├── .gitignore
└── README.md
```

---

## Local Development

```powershell
cd frontend
npm install
npm run dev
```

Build and lint:

```powershell
cd frontend
npm run lint
npm run build
```

### Optional: run the FastAPI backend

The deployed app does not need this. The backend is a server-side reference that loads the same model from Hugging Face.

```powershell
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

- `GET /health` returns the status, device and model name.
- `POST /predict` with `{"text": "your tweet"}` returns the sentiment, score and class probabilities.
- CORS is configured for the local frontend at `http://localhost:5173`.
- `verify_model.py` checks the model files and config on Hugging Face (needs `pip install requests`).
