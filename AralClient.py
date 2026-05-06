import asyncio
import aiohttp
import json
from TokenGenerator import PromptGenerator

import pandas as pd


class Client:

    def __init__(self, model="gpt-oss:120b"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"
        self.request_table = None
        self.response_queue = asyncio.Queue()
        self.generator = None

    def SetGenerator(self, generator):
        self.generator = generator

    def GenerateTable(self):

        request_table = pd.read_csv('Table_requests.csv', sep=';')
        request_table = request_table.dropna(axis=1, how='all')
        request_table['TIMESTAMP'] = pd.to_datetime(request_table['TIMESTAMP'])
        request_table['Delay_Seconds'] = request_table['TIMESTAMP'].diff().dt.total_seconds()
        request_table['Delay_Seconds'] = request_table['Delay_Seconds'].fillna(0.0)
        self.request_table = request_table

    def GeneratePrompt(self, table_index):
        
        context_val = self.request_table['ContextTokens'].iloc[table_index]
        prompt = self.generator.generate(context_val)
        return prompt
    
    async def FetchAndQueue(self, session, prompt, row_index):
        """Hidden helper: Fires the actual HTTP request and puts the result in the Queue."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        try:
            # aiohttp is non-blocking, so it yields control back to the loop here
            async with session.post(self.url, json=payload) as response:
                response.raise_for_status()
                data = await response.json()
                
                # Put the result into the Queue for GetOutput to process
                await self.response_queue.put({
                    "row_index": row_index, 
                    "status": "success", 
                    "data": data
                })
        except Exception as e:
            await self.response_queue.put({
                "row_index": row_index, 
                "status": "error", 
                "error": str(e)
            })

    
    async def SendInput(self):
        """The Producer: Iterates through the table, waits, and fires requests."""
        print("Starting to send inputs...")
        
        # Open an async HTTP session to reuse connections
        async with aiohttp.ClientSession() as session:
            for index, row in self.request_table.iterrows():
                delay = row['Delay_Seconds']
                prompt = self.GeneratePrompt(index)
                
                if delay > 0:
                    print(f"Waiting {delay} seconds before row {index}...")
                    await asyncio.sleep(delay) # Non-blocking wait
                
                print(f"Firing request for row {index}...")
                
                # create_task schedules the request to run in the background 
                # so the loop can immediately move to the next row
                asyncio.create_task(self.FetchAndQueue(session, prompt, index))
            
            # Wait a brief moment to ensure all background tasks finish cleanly
            # Alternatively, you can track the tasks and use asyncio.gather
            await asyncio.sleep(1) 
            print("All inputs have been sent.")

    async def GetOutput(self):
        """The Consumer: Listens to the queue and processes responses."""
        print("Output listener started...")
        while True:
            # This waits idly until something is placed in the queue
            result = await self.response_queue.get()
            
            row_index = result["row_index"]
            
            if result["status"] == "success":
                # Extract the actual AI response text
                ai_text = result["data"].get("response", "No response text.")
                print(f"\n[Response for Row {row_index}]: {ai_text[:100]}...") # Printing first 100 chars
            else:
                print(f"\n[Error for Row {row_index}]: {result['error']}")
                
            # Tell the queue that this specific item has been handled
            self.response_queue.task_done()


    async def TestSingleInput(self, prompt):
        """Sends a single prompt immediately and prints the result. Bypasses the queue."""
        print(f"--- Testing single prompt ---")
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        
        # Open a temporary session just for this test
        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(self.url, json=payload) as response:
                    response.raise_for_status()
                    data = await response.json()
                    
                    ai_text = data.get("response", "No response field found.")
                    tokens_gen = data.get("eval_count", 0)
                    
                    print(f"\n[Test Success]: Generated {tokens_gen} tokens.")
                    print(f"[AI Output]: {ai_text}\n")
                    return data
                    
            except Exception as e:
                print(f"\n[Test Error]: Could not connect or get response. Details: {e}\n")
                return None


async def main():
    TOKENIZER_ID = "NousResearch/Llama-2-7b-hf"
    
    client = Client()
    generator = PromptGenerator(model_name=TOKENIZER_ID)
    client.SetGenerator(generator)

    #prompt = generator.generate(50)
    #await client.TestSingleInput(prompt)

    client.GenerateTable()
    
    # 1. Start the Output listener in the background
    consumer_task = asyncio.create_task(client.GetOutput())
    
    # 2. Run the Input sender
    await client.SendInput()
    
    # 3. Block the script from exiting until the queue is completely empty
    await client.response_queue.join()
    
    # 4. Shut down the consumer task gracefully once everything is done
    consumer_task.cancel()
    print("Done!")

if __name__ == "__main__":

    asyncio.run(main())
