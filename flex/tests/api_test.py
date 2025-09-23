# api_test.py
import requests, json
URL = "http://127.0.0.1:8000/predict_features"
payload = {"features": {
  # put one row from your CSV or synthesized features
}}
r = requests.post(URL, json=payload, timeout=5)
print("status", r.status_code, r.json())
