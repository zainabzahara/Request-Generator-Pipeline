import requests
import json
import pandas as pd
import time
from datetime import datetime
from TokenGenerator import PromptGenerator
import threading
import queue


class Client:
    def __init__(self, model="gpt-oss:120b"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
        self.traces = []

    def generate_prompt(self, file_path, generator, q):
        try:
            df = pd.read_csv(file_path)
            df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])
            
            print(f"Starting batch for {len(df)} rows...")

            # 1. START THE LOOP
            for i in range(len(df)):
                row = df.iloc[i]
                
                token_count = int(row['ContextTokens']) 
                print(f"\n[Batch {i}] Processing {token_count} tokens...")
                
                # 2. Generate the prompt locally
                prompt = generator.generate(token_count)

                # 3. Call the server
                #print(f"Sending request to server...")
                #answer = self.get_output(prompt)    #but I am not printing it so it si not getting used as of right now
                
                # 2. DROP in queue (The User "sends" the request)
                q.put(prompt) 
                print(f"[User] Request {i+1} dropped in the queue.")
                print(f"[User @ {datetime.now().strftime('%H:%M:%S.%f')}] Sent Batch {i+1}")

                
                # 4. Apply the delay based on the NEXT row's timestamp
                if i < len(df) - 1:
                    next_row_time = df['TIMESTAMP'].iloc[i + 1]
                    current_row_time = row['TIMESTAMP']
                    seconds = (next_row_time - current_row_time).total_seconds()
                    
                    if seconds > 0:
                        print(f"Simulating traffic: Waiting {seconds:.4f}s...")
                        # This ensures requests ENTER the queue at CSV intervals
                        time.sleep(seconds)

                # 5. Show the trace for real-time feedback
                #df_history = self.get_history_df()
                #print(f"Latest trace log:\n{df_history.tail(1)}")

            print("\n Batch processing complete.")
            print("\n--- User finished sending. Waiting for Slow Server to clear queue... ---")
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

def slow_server_worker(q, bot):    #here putting the q inside the function is like a walkie talkie, it allows the main thread to put prompts in the box and the worker to take them out and process them
    """ This is the 'Background Worker' """
    while True:
        # Get the next prompt from the box
        prompt = q.get()      #wait for a prompt to appear first
        
        # SIMULATE THE SLOW SERVER (The 2ms delay)
        #time.sleep(0.002 ) # Simulate processing time (2ms)
        #time.sleep(0.02 ) # Simulate processing time (20ms)
        time.sleep(10 ) # Simulate processing time (10s) to exaggerate the queueing effect


        # Use your EXISTING code to send it
        print(f"  [Server] Processing prompt from queue...")
        bot.get_output(prompt) 
        
        # Tell the box the task is done
        print(f"  [Server @ {datetime.now().strftime('%H:%M:%S.%f')}] Processed 1 request.")
        q.task_done()
# --- Execution Block ---
if __name__ == "__main__":
    TOKENIZER_ID = "NousResearch/Llama-2-7b-hf"
    bot = Client()
    gen = PromptGenerator(model_name=TOKENIZER_ID)

    request_box = queue.Queue() # The Box

    # Start the background worker
    t = threading.Thread(target=slow_server_worker, args=(request_box, bot))
    t.daemon = True # This makes the worker stop when the main program stops
    t.start()

    bot.generate_prompt("Table_requests.csv", gen, request_box)


    # Wait for the slow server to finish the last few items in the box
    print("Waiting for server to clear the queue...")
    request_box.join()

    print("\n--- Final Activity Trace ---")
    df_final = bot.get_history_df()
    print(df_final)
    
    df_final.to_csv("my_llm_traces.csv", index=False)
    print("\nAll traces saved to my_llm_traces.csv")