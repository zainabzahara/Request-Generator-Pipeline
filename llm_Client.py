import requests
import json
import pandas as pd
import time
from datetime import datetime
from TokenGenerator import PromptGenerator

class Client:
    def __init__(self, model="gpt-oss:120b"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
        self.traces = []

    def generate_prompt(self, file_path, generator):
        try:
            df = pd.read_csv(file_path)
            df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])
            
            print(f"Starting batch for {len(df)} rows...")

            # 1. START THE LOOP
            for i in range(len(df)):
                row = df.iloc[i]
                
                # CRITICAL: All code below must be indented to be part of the loop!
                token_count = int(row['ContextTokens']) 
                print(f"\n[Batch {i}] Processing {token_count} tokens...")
                
                # 2. Generate the prompt locally
                prompt = generator.generate(token_count)

                # 3. Call the server
                print(f"Sending request to server...")
                answer = self.get_output(prompt)
                
                # Use i+1 for a more human-readable Batch count in print
                print(f"--- Batch {i+1} complete ---")

                # 4. Apply the delay based on the NEXT row's timestamp
                if i < len(df) - 1:
                    next_row_time = df['TIMESTAMP'].iloc[i + 1]
                    current_row_time = row['TIMESTAMP']
                    seconds = (next_row_time - current_row_time).total_seconds()
                    
                    if seconds > 0:
                        print(f"Simulating traffic: Waiting {seconds:.4f}s...")
                        time.sleep(seconds)

                # 5. Show the trace for real-time feedback
                df_history = self.get_history_df()
                print(f"Latest trace log:\n{df_history.tail(1)}")

            print("\n✅ Batch processing complete.")

        except Exception as e:
            print(f"Error in generate_prompt: {e}")

    def get_output(self, prompt):
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        try:
            response = requests.post(self.url, json=payload)
            response.raise_for_status()
            data = response.json()

            trace_entry = {
                "TIMESTAMP": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                "ContextTokens": data.get("prompt_eval_count", 0),
                "GeneratedTokens": data.get("eval_count", 0)
            }
            self.traces.append(trace_entry)
            return data.get("response", "No response found.")
        except Exception as e:
            return f"Connection Error: {e}"

    def get_history_df(self):
        return pd.DataFrame(self.traces)

# --- Execution Block ---
if __name__ == "__main__":
    TOKENIZER_ID = "NousResearch/Llama-2-7b-hf"
    bot = Client()
    gen = PromptGenerator(model_name=TOKENIZER_ID)

    bot.generate_prompt("Table_requests.csv", gen)

    print("\n--- Final Activity Trace ---")
    df_final = bot.get_history_df()
    print(df_final)
    
    df_final.to_csv("my_llm_traces.csv", index=False)
    print("\nAll traces saved to my_llm_traces.csv")