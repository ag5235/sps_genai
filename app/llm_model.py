import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from helper_lib.data_loader import build_prompt


class LLMGenerator:
    # Loads a fine-tuned GPT-2 from Hugging Face and answers questions with it.
    # Used for both the SQuAD model (Module 9 activity) and the RL post-trained model (Assignment 5).
    def __init__(self, model_id="arnav-goenka/gpt2-squad"):
        self.device = torch.device("cpu")  # CPU so it runs the same way inside Docker
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def generate(self, question, context="", max_new_tokens=50):
        # Same prompt template as in training: "Context: ...\nQuestion: ...\nAnswer:"
        prompt = build_prompt(context, question)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy decoding, as in the class notebook
                pad_token_id=self.tokenizer.eos_token_id,
            )
        # Keep only the newly generated tokens (the answer), not the prompt
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()