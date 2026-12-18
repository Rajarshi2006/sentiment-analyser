
import requests
import json

MODEL_ID = "Rishi12032006/Sentiment-Distillbert"

url = f"https://huggingface.co/api/models/{MODEL_ID}"

response = requests.get(url)
response.raise_for_status()

data = response.json()

print("\n--- MODEL FILES ---")
for file in data.get("siblings", []):
    print(file["rfilename"])

print("\n--- MODEL CONFIGURATION ---")

config_url = f"https://huggingface.co/{MODEL_ID}/raw/main/config.json"
config_response = requests.get(config_url)
config_response.raise_for_status()

config = config_response.json()

print("Architecture:", config.get("architectures"))
print("Model type:", config.get("model_type"))
print("Number of labels:", config.get("num_labels"))
print("ID to label:", config.get("id2label"))
print("Label to ID:", config.get("label2id"))
