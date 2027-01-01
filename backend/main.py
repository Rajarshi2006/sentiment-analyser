
import re
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Hugging Face model
MODEL_ID = "Rishi12032006/Sentiment-Distillbert"

# Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("Loading trained model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.to(device)
model.eval()

print("Model loaded successfully!")


id2label = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

app = FastAPI(title="Twitter Sentiment API")

# Allow React frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TweetRequest(BaseModel):
    text: str


# Original notebook preprocessing
def clean_text(text):
    text = str(text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'&amp;|&lt;|&gt;', ' ', text)
    text = re.sub(r'[^A-Za-z0-9\s\'\.,!?]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


@app.get("/")
def home():
    return {"message": "Twitter Sentiment API is running"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": str(device),
        "model": MODEL_ID
    }


@app.post("/predict")
def predict(request: TweetRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a tweet."
        )

    cleaned = clean_text(request.text)

    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        max_length=64
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    pred_id = torch.argmax(probabilities).item()

    return {
        "original_text": request.text,
        "cleaned_text": cleaned,
        "sentiment": id2label[pred_id],
        "score": round(probabilities[pred_id].item(), 4),
        "probabilities": {
            id2label[i]: round(probabilities[i].item(), 4)
            for i in range(3)
        }
    }
