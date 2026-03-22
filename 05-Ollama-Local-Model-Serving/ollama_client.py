import requests
import json

def chat_with_ollama(model_name, prompt):
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to Ollama. Is the server running on localhost:11434?"
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    # Ensure you have pulled the model first: ollama pull llama3
    model = "llama3"
    prompt = "Explain quantum computing in one sentence."
    print(f"Querying model '{model}'...")
    # response = chat_with_ollama(model, prompt)
    # print("Response:", response)
    print("Ollama Client script ready. Ensure Ollama service is running locally.")
