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
        self.trace_lock = threading.Lock()

    # -------------------------------------------------
    # PRODUCER (USER SIDE)
    # -------------------------------------------------
    def generate_prompt(self, file_path, generator, q):

        try:
            df = pd.read_csv(file_path, sep=';')
            # Remove any empty columns caused by a trailing semicolon at the end of the header row
            df = df.dropna(axis=1, how='all')
            df.columns = df.columns.str.strip()

            # Now this will work perfectly because 'TIMESTAMP' is parsed as its own column!
            df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])
            print(f"Starting batch for {len(df)} rows...\n")

            for i in range(len(df)):

                row = df.iloc[i]
                
                # Safer index-based or name-based extraction now that columns are split correctly
                token_count = int(row['ContextTokens'])
                generated_token_target = int(row['GeneratedTokens'])
                
                print(f"[Batch {i}] Processing {token_count} tokens...")
                # generate prompt
                prompt = generator.generate(token_count)

                # push into queue (ASYNC HANDOFF)
                q.put((i, prompt, token_count, generated_token_target))
                
                print(f"[User] Request {i+1} queued at {datetime.now().strftime('%H:%M:%S.%f')}")
                print(f"Queue Size: {q.qsize()}")

                # -------------------------------------------------
                # IMPORTANT: CSV TIMING DELAY (USER ARRIVAL MODEL)
                # -------------------------------------------------
                if i < len(df) - 1:

                    # Using index position 0 for the timestamp column
                    current_time = pd.to_datetime(df.iloc[i, 0])
                    next_time = pd.to_datetime(df.iloc[i + 1, 0])

                    delay = (next_time - current_time).total_seconds()

                    if delay > 0:
                        time.sleep(delay)

            print("\nProducer finished sending requests.\n")

        except Exception as e:
            print(f"Producer Error: {e}")

    # -------------------------------------------------
    # LLM CALL
    # -------------------------------------------------
    def get_output(self, prompt, requested_gen_length):
        # Reverting back to the standard root-level payload keys that vLLM expects,
        # exactly as seen in the async_request functions from your professor's repo.
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "max_tokens": requested_gen_length, # OpenAI/vLLM standard parameter name
            #"ignore_eos_token": True, # Forces server to not stop early
            #"temperature": 0.0 # Keeps output deterministic for benchmarking
            #"options": {
            #    "num_predict": requested_gen_length,  # This forces Ollama's exact token cap
            "temperature": 0.0                   # Keeps processing speeds stable for benchmarks
            #}
        }

        try:
            response = requests.post(self.url, json=payload)
            response.raise_for_status()
            data = response.json() 

            with self.trace_lock:
                self.traces.append({
                    "TIMESTAMP": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                    # NOT THIS    --> Pulling Ollama's internal performance metrics keys:
                    # BUT RATHER: --> These will now capture the GENUINE performance of the altered vLLM engine
                    "ContextTokens": data.get("prompt_eval_count", 0) or len(prompt.split()), 
                    "GeneratedTokens": data.get("eval_count", 0) or requested_gen_length,
                })

            return data.get("response", "Data processed")

        except Exception as e:
            return f"Connection Error: {e}"

    def get_history_df(self):
        with self.trace_lock:
            return pd.DataFrame(self.traces)


# -------------------------------------------------
# WORKER (SERVER SIDE)
# -------------------------------------------------
def slow_server_worker(q, bot, worker_id):

    while True:
        # FIX 2: Must unpack 4 elements from the queue tuple to match what the producer puts in!
        index, prompt, token_count, target_gen = q.get()
        print(f"[Worker-{worker_id}] Picked Request {index}")

        # -------------------------------------------------
        # SLOW SERVER SIMULATION (COMMENTED ON PURPOSE)
        # -------------------------------------------------
        # time.sleep(10)

        print(f"[Worker-{worker_id}] Processing...")

        # FIX 3: Pass target_gen parameter forward to your endpoint handler
        response = bot.get_output(prompt, requested_gen_length=target_gen)
        print(f"[Worker-{worker_id}] Done Request {index}")

        q.task_done()


# -------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------
if __name__ == "__main__":

    TOKENIZER_ID = "NousResearch/Llama-2-7b-hf"

    bot = Client()
    gen = PromptGenerator(model_name=TOKENIZER_ID)

    request_box = queue.Queue()

    # -------------------------------------------------
    # START 2 WORKERS (IMPORTANT CHANGE)
    # -------------------------------------------------
    NUM_WORKERS = 2

    for i in range(NUM_WORKERS):

        t = threading.Thread(
            target=slow_server_worker,
            args=(request_box, bot, i + 1)
        )

        t.daemon = True
        t.start()

    # -------------------------------------------------
    # START PRODUCER
    # -------------------------------------------------
    bot.generate_prompt("Table_requests.csv", gen, request_box)

    # -------------------------------------------------
    # WAIT FOR COMPLETION
    # -------------------------------------------------
    print("\nWaiting for server to clear queue...\n")
    request_box.join()

    # -------------------------------------------------
    # RESULTS
    # -------------------------------------------------
    df_final = bot.get_history_df()

    print("\n--- FINAL TRACE ---")
    print(df_final)

    df_final.to_csv("my_llm_traces.csv", index=False)

    print("\nSaved traces to my_llm_traces.csv")