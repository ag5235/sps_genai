import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from helper_lib.data_loader import get_squad_loaders, build_prompt
from helper_lib.trainer import train_llm
from helper_lib.utils import get_device

# Module 9 Class Activity: fine-tune GPT-2 (openai-community/gpt2) for question answering on SQuAD
BASE_MODEL = "openai-community/gpt2"
HUB_MODEL_ID = "arnav-goenka/gpt2-squad"   # where the fine-tuned model is uploaded on Hugging Face
LOCAL_DIR = "checkpoints/gpt2-squad"        # local copy (checkpoints/ is not committed to GitHub)

device = get_device()
print("Using device:", device)

# 1. Tokenizer: GPT-2 has no padding token, so we reuse the end-of-text token (as in the class notebook)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

# 2. Data: train and test loaders on SQuAD (class notebook settings: 4000 train, 200 eval, max 384 tokens)
# Lighter than the class notebook's GPU settings (4000 examples, 384 tokens) so it trains on a MacBook Air:
# fewer examples, and examples longer than 256 tokens are skipped
train_loader, eval_loader, eval_raw = get_squad_loaders(tokenizer, n_train=2000, n_eval=100, max_len=256, batch_size=4)
print(f"Train batches: {len(train_loader)}, eval batches: {len(eval_loader)}")

# 3. The "base model" with pre-trained weights
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
model.config.pad_token_id = tokenizer.eos_token_id

# 4. Fine-tune (1 epoch, AdamW lr 5e-5, as in Module 9 Practical 2)
model = train_llm(model, train_loader, eval_loader, device=device, epochs=1, lr=5e-5)

# 5. Quick test on 3 held-out questions (greedy decoding, as in the class notebook)
model.eval()
for row in eval_raw.select(range(3)):
    prompt = build_prompt(row["context"], row["question"])
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=24, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\nQ: {row['question']}\nModel: {answer.strip()}\nTrue:  {row['answers']['text'][0]}")

# 6. Save locally and upload to Hugging Face (the API and Docker load it from there)
model.save_pretrained(LOCAL_DIR)
tokenizer.save_pretrained(LOCAL_DIR)
model.push_to_hub(HUB_MODEL_ID)
tokenizer.push_to_hub(HUB_MODEL_ID)
print(f"\nUploaded to https://huggingface.co/{HUB_MODEL_ID}")