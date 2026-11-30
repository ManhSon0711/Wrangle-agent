"""Quick check that the Agentaus API key works. Run: python test_api.py"""

import json
import os

import requests
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("AGENTAUS_API_KEY")
if not key:
    raise SystemExit("AGENTAUS_API_KEY missing — create a .env file (see .env.example)")

r = requests.post(
    "https://agentaus.com.au/api/v1/chat/completions",
    headers={"Authorization": f"Bearer {key}", "Accept": "*/*"},
    json={
        "model": "agentaus",
        "stream": False,
        "messages": [{"role": "user", "content": "Reply with exactly: hello from agentaus"}],
    },
    timeout=60,
)
print("Status:", r.status_code)
print(r.text[:2000])
