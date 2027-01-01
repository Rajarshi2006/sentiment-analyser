# Sentiment Analyser

A 3-class Sentiment Analysis web application (`negative`, `neutral`, `positive`) powered by a fine-tuned **DistilBERT** model running **100% client-side in the browser** via **Transformers.js** and **ONNX Runtime WebAssembly**.

- **Live App:** https://sentiment-analyser-peach.vercel.app
- **Model (ONNX + PyTorch):** https://huggingface.co/Rishi12032006/Sentiment-Distillbert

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
