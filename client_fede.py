import requests
import json
from TokenGenerator import PromptGenerator

class Client:
#    def __init__(self, model="gpt-oss:120b", host="http://localhost:11434"):
#        self.url = f"{host}/api/generate"
#        self.model = model
    def __init__(self, model="gpt-oss:120b"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
    def generate_prompt(self, user_input):
        
        return f"System: Provide a concise technical answer. \nUser: {user_input}"

    def get_output(self, prompt):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }

        try:
            response = requests.post(self.url, json=payload)
            response.raise_for_status() # Check for errors
            return response.json().get("response", "No response field found.")
        except requests.exceptions.RequestException as e:
            return f"Connection Error: {e}"

# --- Execution Block ---
if __name__ == "__main__":
    # 1. Setup the client
    bot = Client()
    generator = PromptGenerator("NousResearch/Llama-2-7b-hf")

    # 2. Generation and sending (required loop)
    requested_tokens = 100
    prompt_perfect = generator.generate(requested_tokens)

    # 3. Get and print output and shoot request through
    answer = bot.get_output(prompt_perfect)
    
    print(f"--- Sent {requested_tokens} tokens ---")
    print(f"--- Server Output ---\n{answer}")
    
    print(f"--- Server Output ---\n{answer}")