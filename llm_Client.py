import requests
import json
from TokenGenerator import PromptGenerator
import pandas as pd
import csv
from datetime import datetime
import time
class Client:
    def __init__(self, model="gpt-oss:120b"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
        #create an empty list to store the traces
        self.traces = []

    def generate_prompt(self, file_path, generator):
                try:
                    #with open(file_path, "r") as f:
                    #    reader = list(csv.reader(f))
                    #    for i in range(1, len(reader)):
                    #        row = reader[i]
                    #        print(f"Row {i}: {row}")  
                            # introducing the delay here to see the output of each row before moving to the next one, this is for real time feedback and to make sure the code is working as expected
                    #loading CSV with pandas to make it easier to read and manipulate the data, this is for real time feedback and to make sure the code is working as expected

                    df = pd.read_csv(file_path)

                    # Convert text to actual time objects
                    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])
                    
                    print(f"Starting batch for {len(df)} rows...")

                    # Do math with time
                    time_diff = df['TIMESTAMP'].iloc[1] - df['TIMESTAMP'].iloc[0]
                    seconds = time_diff.total_seconds()
                    #print(f"Standard delay: {seconds} seconds")

                    #starting the loop to go through each row of the CSV, this is for real time feedback and to make sure the code is working as expected
                    for i in range(len(df)):
                        row = df.iloc[i]
                        # row[1] is 'ContextTokens' in your CSV
                        token_count = int(row['ContextTokens']) 
                        print(f"\n[Batch {i}] Processing {token_count} tokens...")
            
                    # 1. Generate the prompt
                    prompt = generator.generate(token_count)

                    # 2. Call the server (This adds the entry to self.traces)
                    # 3. Get and print output and shoot request through the server again to get the response and print it, this is for real time feedback

                    answer = self.get_output(prompt)
                    print(f"--- Sent {prompt} tokens ---")
                    print(f"--- Server Output ---\n{answer}")

                    # 3. Apply the delay AFTER the response
                    # We only wait if it's NOT the very last row (to save time)
                    if i < len(df) - 1:
                        print(f"Waiting {seconds}s before next request...")
                        time.sleep(seconds)

                    # 4. Show the trace for real-time feedback
                    df_history = self.get_history_df()
                    print(f"Current trace logged:\n{df_history.tail(1)}")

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
    