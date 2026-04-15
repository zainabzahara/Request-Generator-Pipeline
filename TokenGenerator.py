# pip install transformers
from transformers import AutoTokenizer

class PromptGenerator:
    # A default text block, used to create meaningful output
    DEFAULT_CORPUS = """
    Artificial intelligence is a fascinating field of computer science that aims to create systems 
    capable of performing tasks that typically require human intelligence. These tasks include 
    learning, reasoning, problem-solving, perception, and language understanding. Over the past 
    few decades, the field has seen remarkable progress, driven by advances in machine learning 
    and deep neural networks. Today, AI applications are ubiquitous, ranging from virtual 
    assistants on our smartphones to recommendation systems on streaming platforms. As technology 
    continues to evolve, researchers are pushing the boundaries of what is possible, exploring 
    new architectures and training methodologies. The ultimate goal for many is the development 
    of artificial general intelligence, a system that can understand, learn, and apply its 
    intelligence to any problem, much like a human being. However, this pursuit also raises 
    important ethical and societal questions that must be carefully considered by engineers and 
    policymakers alike.
    
    """
    # 100 or 120 words should be ok to start;
    def __init__(self, model_name: str, custom_corpus: str = None):
        """
        Initializes the generator. This runs ONCE when you create the object,
        loading the heavy tokenizer files into memory so future generations are instant.
        """
        self.model_name = model_name
        self.corpus = custom_corpus if custom_corpus else self.DEFAULT_CORPUS
        
        print(f"Initializing Generator. Loading tokenizer for '{self.model_name}'...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        except Exception as e:
            raise ValueError(f"Error loading tokenizer: Make sure '{self.model_name}' is a valid Hugging Face ID.\nDetails: {e}")

        # --- Performance Optimization ---
        # We pre-translate the entire corpus into token IDs right now, 
        # so we don't have to do it every time you ask for a prompt.
        self.base_token_ids = self.tokenizer.encode(self.corpus, add_special_tokens=False)

        # Pre-check if the server adds a BOS (Begin of Sentence) token
        test_encode = self.tokenizer.encode("test", add_special_tokens=True)
        self.adds_bos = len(test_encode) > 1 and test_encode[0] == self.tokenizer.bos_token_id
        print("Initialization complete. Ready to generate.")

    def generate(self, num_tokens: int) -> str:
            """
            Generates a string that equals exactly `num_tokens`.
            Includes a dynamic correction loop to account for SentencePiece compression.
            """
            if num_tokens <= 0:
                return ""

            target_length = num_tokens
            # if self.adds_bos:
            #     target_length = max(1, num_tokens - 1)

            # 1. Multiply the base tokens if we need a massive prompt
            working_token_ids = self.base_token_ids
            if len(working_token_ids) < target_length:
                multiplier = (target_length // len(working_token_ids)) + 1
                working_token_ids = working_token_ids * multiplier

            # 2. Make the initial slice and decode it
            rough_slice = working_token_ids[:target_length]
            output_prompt = self.tokenizer.decode(rough_slice)

            # 3. THE CORRECTION LOOP
            # We re-encode the text to see what the server will ACTUALLY see
            actual_ids = self.tokenizer.encode(output_prompt, add_special_tokens=self.adds_bos)

            # If the tokenizer compressed the text when gluing it together (e.g., 149 instead of 154)
            # we append a safe, 1-token word until the count is perfect.
            while len(actual_ids) < num_tokens:
                output_prompt += " hello"
                actual_ids = self.tokenizer.encode(output_prompt, add_special_tokens=self.adds_bos)
                
            # If the tokenizer somehow expanded the text (rare, but possible with weird slicing)
            # we carefully trim characters off the end until it matches.
            while len(actual_ids) > num_tokens:
                output_prompt = output_prompt[:-1] 
                actual_ids = self.tokenizer.encode(output_prompt, add_special_tokens=self.adds_bos)

            return output_prompt

# ==========================================
# Example Usage
# ==========================================
if __name__ == "__main__":
    SERVER_MODEL_NAME = "NousResearch/Llama-2-7b-hf" 
    
    try:
        # Step 1: Create the generator object (This takes a second to load)
        my_generator = PromptGenerator(SERVER_MODEL_NAME)
        
        # You can also do: 
        # my_generator = ExactPromptGenerator(SERVER_MODEL_NAME, custom_corpus="Your text here")
        
        while True:
            # Step 2: Use the object (This is now instant)
            user_input = input("\nEnter exact tokens needed (or type 'quit' to exit): ")
            
            if user_input.lower() in ['q', 'quit', 'exit']:
                break
                
            x = int(user_input)
            result = my_generator.generate(x)
            
            print("-" * 50)
            print(result)
            print("-" * 50)
            
    except ValueError as e:
        print(f"Invalid input: {e}")