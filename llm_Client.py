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
            df = pd.read_csv(file_path)
            df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])

            print(f"Starting batch for {len(df)} rows...\n")

            for i in range(len(df)):

                row = df.iloc[i]
                token_count = int(row['ContextTokens'])

                print(f"[Batch {i}] Processing {token_count} tokens...")

                # generate prompt
                prompt = generator.generate(token_count)

                # push into queue (ASYNC HANDOFF)
                q.put((i, prompt, token_count))

                print(f"[User] Request {i+1} queued at {datetime.now().strftime('%H:%M:%S.%f')}")
                print(f"Queue Size: {q.qsize()}")

                # -------------------------------------------------
                # IMPORTANT: CSV TIMING DELAY (USER ARRIVAL MODEL)
                # -------------------------------------------------
                if i < len(df) - 1:

                    current_time = df['TIMESTAMP'].iloc[i]
                    next_time = df['TIMESTAMP'].iloc[i + 1]

                    delay = (next_time - current_time).total_seconds()

                    if delay > 0:
                        time.sleep(delay)

            print("\nProducer finished sending requests.\n")

        except Exception as e:
            print(f"Producer Error: {e}")

    # -------------------------------------------------
    # LLM CALL
    # -------------------------------------------------
    def get_output(self, prompt):

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }

        try:
            response = requests.post(self.url, json=payload)
            response.raise_for_status()
            data = response.json()

            with self.trace_lock:
                self.traces.append({
                    "TIMESTAMP": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                    "ContextTokens": data.get("prompt_eval_count", 0),
                    "GeneratedTokens": data.get("eval_count", 0)
                })

            return data.get("response", "No response found.")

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

        index, prompt, token_count = q.get()

        print(f"[Worker-{worker_id}] Picked Request {index}")

        # -------------------------------------------------
        # SLOW SERVER SIMULATION (COMMENTED ON PURPOSE)
        # -------------------------------------------------
        # time.sleep(10)

        print(f"[Worker-{worker_id}] Processing...")

        response = bot.get_output(prompt)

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