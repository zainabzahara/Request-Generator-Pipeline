import requests
import json
from TokenGenerator import PromptGenerator
import pandas as pd
import csv
from datetime import datetime

class Client:
    def __init__(self, model="gpt-oss:120b"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
        #create an empty list to store the traces
        self.traces = []

    def generate_prompt(self, file_path, generator):
            try:
                with open(file_path, "r") as f:
                    reader = list(csv.reader(f))
                    for i in range(1, len(reader)):
                        row = reader[i]
                        print(f"Row {i}: {row}")  
                    
                        # Everything below MUST be indented to align with 'row = reader[i]'
                        token_count = int(row[1])
                        print(f" [Batch {i}] Processing {token_count} tokens...")
                        
                        # 1. Generate the prompt
                        prompt = generator.generate(token_count)

                        # 2. Call the server (This adds the entry to self.traces)
                        
                        # 3. Get and print output and shoot request through the server again to get the response and print it, this is for real time feedback

                        answer = self.get_output(prompt)
                        print(f"--- Sent {prompt} tokens ---")
                        print(f"--- Server Output ---\n{answer}")
                        
                        print(f"--- Server Output ---\n{answer}")

                        #putthing the code for pretting the output here, so it is part of the loop
                        print(f" [Batch {i}] Server response received. Current trace:")
                        df = self.get_history_df()
                        print(df.tail(1))  # this part here isgiving the real time feedback  


                    # This line is outside the loop
                    print("\nBatch processing complete.")
            except (IndexError, ValueError) as e:
                print(f"Error occurred while reading CSV: {e}")
    def get_output(self, prompt):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }

        try:
            response = requests.post(self.url, json=payload)
            response.raise_for_status() # Check for errors
            data = response.json()

            trace_entry = {
                "TIMESTAMP": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                "ContextTokens": data.get("prompt_eval_count", 0),
                "GeneratedTokens": data.get("eval_count", 0)
            }
            self.traces.append(trace_entry) #this part is for self corrections, it prints the erros when connections is crashing

            # -----------------------
            
            # the important thing over here is promt_eval_count = howmany tokens the server received (Context)
            # eval_count = how many tokens the server generated (Response)

            return data.get("response", "No response field found.")
        except requests.exceptions.RequestException as e:
            return f"Connection Error: {e}"

    def get_history_df(self):
            """Converts the collected traces into a Pandas DataFrame."""
            return pd.DataFrame(self.traces)

# --- Execution Block ---
if __name__ == "__main__":

    # 1. Setup the Client and the Token Generator
    # Use a tokenizer that matches your server model's architecture
    TOKENIZER_ID = "NousResearch/Llama-2-7b-hf"

    # 1. Setup the client
    bot = Client()
    gen = PromptGenerator(model_name=TOKENIZER_ID)

    # 2. Generate the prompt based on user input
    #user_query = input("Whats on your mind:, ")
    #final_prompt = bot.generate_prompt(user_query)

# Trigger the Batch process
    # This will read the file and go through it line by line automatically
    bot.generate_prompt("Table_requests.csv", gen)

    # After the loop finishes, save ALL results into one file
    print("\n--- Final Activity Trace ---")
    df = bot.get_history_df()
    print(df)
    
    df.to_csv("my_llm_traces.csv", index=False)
    print("\nAll traces saved to my_llm_traces.csv")
    