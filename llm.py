
import os
import requests

from dotenv import load_dotenv


load_dotenv()


OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/generate"
).strip()

OLLAMA_CHAT_URL = os.getenv(
    "OLLAMA_CHAT_URL",
    "http://localhost:11434/api/chat"
).strip()

MODEL_NAME = "llama3.2:3b"


# --------------------------------------------------
# Existing text generation
# --------------------------------------------------

def generate_response(prompt):

    if not prompt.strip():
        return "Please enter a valid prompt."

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return result["response"]

    except requests.exceptions.RequestException as error:

        return f"Error communicating with Ollama: {error}"


# --------------------------------------------------
# Chat generation with tool support
# --------------------------------------------------

def generate_chat_response(messages, tools=None):

    if not messages:
        raise ValueError("Messages cannot be empty.")

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False
    }

    if tools:
        payload["tools"] = tools

    try:

        response = requests.post(
            OLLAMA_CHAT_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return result["message"]

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Error communicating with Ollama: {error}"
        ) from error


# --------------------------------------------------
# Test existing text generation
# --------------------------------------------------

if __name__ == "__main__":

    question = input("Enter your question: ")

    answer = generate_response(question)

    print("\nAI Response:")
    print(answer)
