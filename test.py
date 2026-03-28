import requests

response = requests.post(
    "http://127.0.0.1:11434/api/embeddings",
    json={
        "model": "nomic-embed-text",
        "prompt": "hello world"
    }
)

print(response.status_code)
print(response.json())