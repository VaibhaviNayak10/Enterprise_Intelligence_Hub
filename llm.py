import requests


OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL_NAME = "llama3.2:3b"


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


if __name__ == "__main__":

    question = input("Enter your question: ")

    answer = generate_response(question)

    print("\nAI Response:")
    print(answer)