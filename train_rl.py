import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from helper_lib.data_loader import get_format_warmup_loader, get_squad_prompts
from helper_lib.trainer import train_llm, train_rl
from helper_lib.evaluator import evaluate_format
from helper_lib.utils import get_device

# Assignment 5: post-train the Module 9 model (GPT-2 fine-tuned on SQuAD) with RL so that answers
# start with "That is a great question" and end with "Let me know if you have any other questions."
START_MODEL = "arnav-goenka/gpt2-squad"      # Module 9 Class Activity model
HUB_MODEL_ID = "arnav-goenka/gpt2-squad-rl"  # post-trained model, uploaded to Hugging Face
LOCAL_DIR = "checkpoints/gpt2-squad-rl"

device = get_device()
print("Using device:", device)

tokenizer = AutoTokenizer.from_pretrained(START_MODEL)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(START_MODEL).to(device)

# Held-out questions (SQuAD validation) used to measure the format at every stage
eval_prompts = get_squad_prompts(tokenizer, split="validation", n=40, seed=7)
results = {}

def report(stage, sampled=True):
    rates, examples = evaluate_format(model, tokenizer, eval_prompts, device, do_sample=False)
    results[f"{stage} (greedy)"] = rates
    print(f"\n[{stage}] greedy : {rates}")
    if sampled:
        rates_s, _ = evaluate_format(model, tokenizer, eval_prompts, device, do_sample=True)
        results[f"{stage} (sampled)"] = rates_s
        print(f"[{stage}] sampled: {rates_s}")
    print(f"[{stage}] example: {examples[0]}")

# 0. The Module 9 model before post-training (expected: never uses the format)
report("0. SQuAD model", sampled=False)

# 1. Small warm-up ("cold start"): 128 examples in the format, 2 epochs
warmup_loader = get_format_warmup_loader(tokenizer, n_examples=128, batch_size=4)
model = train_llm(model, warmup_loader, warmup_loader, device=device, epochs=2, lr=5e-5)
report("1. After warm-up")

# 2. RL post-training: REINFORCE with group-relative advantages and the rule-based format reward
train_prompts = get_squad_prompts(tokenizer, split="train", n=300, seed=1)
model, reward_history = train_rl(model, tokenizer, train_prompts, device=device,
                                 steps=150, group_size=4, lr=1e-5)
for i in range(0, len(reward_history), 25):
    chunk = reward_history[i:i + 25]
    print(f"RL steps {i:3d}-{i + len(chunk) - 1:3d}: average reward {sum(chunk) / len(chunk):.2f} / 3")
report("2. After RL")

# 3. Save the numbers (for the README) and upload the model to Hugging Face
with open("rl_training_log.json", "w") as f:
    json.dump({"format_rates": results, "reward_history": reward_history}, f, indent=2)
model.save_pretrained(LOCAL_DIR)
tokenizer.save_pretrained(LOCAL_DIR)
model.push_to_hub(HUB_MODEL_ID)
tokenizer.push_to_hub(HUB_MODEL_ID)
print(f"\nUploaded to https://huggingface.co/{HUB_MODEL_ID}")