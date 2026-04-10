import requests
import json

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

    # 2. Generate the prompt based on user input
    user_query = input("Whats on your mind:, ")
    final_prompt = bot.generate_prompt(user_query)

    # 3. Get and print output
    print(f"Sending Prompt: {final_prompt}\n")
    answer = bot.get_output(final_prompt)
    
    print(f"--- Server Output ---\n{answer}")