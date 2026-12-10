import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from helper_lib.data_loader import get_squad_prompts
from helper_lib.evaluator import squad_scores, strip_format
from helper_lib.utils import get_device

# Compare models on the same held-out SQuAD questions with Exact Match and F1, as in Module 9 Practical 2:
# base GPT-2, GPT-2 fine-tuned on SQuAD (Module 9 activity), and the RL post-trained model (Assignment 5)
MODELS = {
    "Base GPT-2": "openai-community/gpt2",
    "Fine-tuned on SQuAD (Module 9)": "arnav-goenka/gpt2-squad",
    "After RL post-training (Assignment 5)": "arnav-goenka/gpt2-squad-rl",
}
device = get_device()
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
eval_examples = get_squad_prompts(tokenizer, split="validation", n=100, seed=42)


def generate_answers(model, max_new_tokens):
    # Greedy decoding and "keep the first line only", as in the class notebook
    answers = []
    for item in eval_examples:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        answers.append(text.strip().split("\n")[0].strip())
    return answers


results = {}
for name, model_id in MODELS.items():
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()
    is_rl = "RL" in name
    answers = generate_answers(model, max_new_tokens=60 if is_rl else 24)
    em, f1 = squad_scores(answers, eval_examples)
    results[name] = {"EM (%)": round(em, 1), "F1 (%)": round(f1, 1)}
    print(f"{name}: EM {em:.1f}, F1 {f1:.1f}")
    if is_rl:
        # Score only the answer part, without the format sentences
        em_a, f1_a = squad_scores([strip_format(a) for a in answers], eval_examples)
        results[name + ", answer only"] = {"EM (%)": round(em_a, 1), "F1 (%)": round(f1_a, 1)}
        print(f"{name}, answer only: EM {em_a:.1f}, F1 {f1_a:.1f}")
    print(f"  example: {answers[0]}  |  true: {eval_examples[0]['answers'][0]}")
    del model

with open("squad_eval_results.json", "w") as f:
    json.dump(results, f, indent=2)