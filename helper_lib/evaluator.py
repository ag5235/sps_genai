import torch


def evaluate_model(model, data_loader, criterion, device='cpu'):
    test_correct = 0
    test_total = 0
    running_loss = 0.0

    model.eval()
    with torch.no_grad():
        for test_images, test_labels in data_loader:
            test_images = test_images.to(device)
            test_labels = test_labels.to(device)
            test_outputs = model(test_images)

            loss = criterion(test_outputs, test_labels)
            running_loss += loss.item()

            _, test_predicted = torch.max(test_outputs.data, 1)
            test_total += test_labels.size(0)
            test_correct += (test_predicted == test_labels).sum().item()

    avg_loss = running_loss / len(data_loader)
    accuracy = 100 * test_correct / test_total
    return avg_loss, accuracy



# ---------------------------------------------------------------
# Assignment 5: rule-based reward and format evaluation for RL post-training
# ---------------------------------------------------------------
def format_reward(text, true_answers):
    # Rule-based reward (Module 11): no human labels, just rules we define. Maximum = 3
    clean = text.strip().lower()
    reward = 0.0
    if clean.startswith("that is a great question"):
        reward += 1.0   # correct opening
    if clean.rstrip(" .!").endswith("let me know if you have any other questions"):
        reward += 1.0   # correct closing
    if any(answer.lower() in clean for answer in true_answers):
        reward += 1.0   # still contains the right answer
    return reward


def evaluate_format(model, tokenizer, prompts, device='cpu', max_new_tokens=48, do_sample=False):
    # Share of answers with the right opening, the right closing, the correct answer, and all three
    model.eval()
    counts = {"start": 0, "end": 0, "correct": 0, "full_format": 0}
    examples = []
    for item in prompts:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
                                    pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        clean = text.lower()
        has_start = clean.startswith("that is a great question")
        has_end = clean.rstrip(" .!").endswith("let me know if you have any other questions")
        counts["start"] += has_start
        counts["end"] += has_end
        counts["correct"] += any(a.lower() in clean for a in item["answers"])
        counts["full_format"] += has_start and has_end
        examples.append(text)
    rates = {k: 100.0 * v / len(prompts) for k, v in counts.items()}
    return rates, examples


# ---------------------------------------------------------------
# Official SQuAD metrics: Exact Match and F1 (copied from Module 9 Practical 2)
# ---------------------------------------------------------------
import re
import string
from collections import Counter
import numpy as np


def _normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(prediction, reference):
    pred, ref = _normalize(prediction).split(), _normalize(reference).split()
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def squad_scores(predictions, examples):
    """Official SQuAD exact match and F1 (best over the reference answers), in %."""
    em = [max(float(_normalize(p) == _normalize(r)) for r in e["answers"]) for p, e in zip(predictions, examples)]
    f1 = [max(_f1(p, r) for r in e["answers"]) for p, e in zip(predictions, examples)]
    return 100 * np.mean(em), 100 * np.mean(f1)


def strip_format(text):
    # Added for Assignment 5: remove the format sentences so only the answer itself is scored
    text = re.sub(r"^\s*that is a great question!?\s*(the answer is)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*\.?\s*let me know if you have any other questions\.?\s*$", "", text, flags=re.I)
    return text.strip().rstrip(".")