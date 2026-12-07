import gradio as gr
import requests

LOCAL_OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
MODEL_NAME = "codellama:7b-instruct"  # Or whichever model name you pulled in Ollama


def generate_response(prompt: str, temperature: float):
    if not prompt.strip():
        return "Please enter a prompt."

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": 8192,
            "num_predict": 2048,
            "temperature": temperature
        }
    }

    try:
        response = requests.post(LOCAL_OLLAMA_ENDPOINT, json=payload, timeout=300)
        response.raise_for_status()
        return response.json().get("response", "No response generated.")
    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to Ollama. Make sure Ollama is running on port 11434."
    except Exception as e:
        return f"An error occurred: {str(e)}"


gui = gr.Interface(
    fn=generate_response,
    inputs=[
        gr.Textbox(
            lines=5,
            label="Your Prompt",
            placeholder="e.g., Write a Python function to check if a string is a palindrome..."
        ),
        gr.Slider(
            minimum=0.0,
            maximum=1.0,
            value=0.1,
            step=0.1,
            label="Temperature"
        )
    ],
    outputs=gr.Textbox(lines=15, label="Assistant Response"),
    title=f"Local AI Coding Assistant ({MODEL_NAME})",
    description="Running 100% locally via Ollama and Gradio."
)

if __name__ == "__main__":
    gui.launch(server_name="127.0.0.1", server_port=8000)