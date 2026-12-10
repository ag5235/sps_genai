import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_data_loader(data_dir, batch_size=32, train=True, image_size=None):
    # Same transform as the class notebook, plus an optional resize
    transform_steps = []
    if image_size is not None:
        transform_steps.append(transforms.Resize((image_size, image_size)))
    transform_steps.append(transforms.ToTensor())
    transform = transforms.Compose(transform_steps)

    dataset = datasets.CIFAR10(
        root=data_dir, train=train, download=True, transform=transform
    )

    # Shuffle the training data, keep the test data in order (same as class)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=train)
    return loader

from torch.utils.data import random_split


def get_train_val_loaders(data_dir, batch_size=32, image_size=None, val_size=5000):
    # Same transform as get_data_loader
    transform_steps = []
    if image_size is not None:
        transform_steps.append(transforms.Resize((image_size, image_size)))
    transform_steps.append(transforms.ToTensor())
    transform = transforms.Compose(transform_steps)

    full_train = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )

    # Hold back val_size training images as a validation set (fixed seed so the split is repeatable)
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(
        full_train, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

def get_mnist_loader(data_dir, batch_size=128, train=True):
    # Normalize pixels to [-1, 1] to match the generator's Tanh output
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST(root=data_dir, train=train, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=train)
    return loader


def get_cifar10_loader(data_dir, batch_size=128, train=True, normalize=False):
    # CIFAR-10 at its original 32x32 size
    # normalize=True  -> pixels in [-1, 1] (energy model, as in Module 8 Practical 1)
    # normalize=False -> pixels in [0, 1]  (diffusion model normalizes them itself, as in Practical 2)
    transform_steps = [transforms.ToTensor()]
    if normalize:
        transform_steps.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    transform = transforms.Compose(transform_steps)

    dataset = datasets.CIFAR10(root=data_dir, train=train, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=train)
    return loader


# ---------------------------------------------------------------
# Module 9 Class Activity / Assignment 5: SQuAD data for fine-tuning GPT-2
# (prompt template, encoding and padding from Module 9 Practical 2)
# ---------------------------------------------------------------
from datasets import load_dataset


def build_prompt(context, question):
    # Every example uses the same template; at test time the model writes the text after "Answer:"
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


def encode_example(tokenizer, context, question, answer, max_len):
    # Token ids for prompt + answer; labels are -100 on the prompt so only the answer is learned
    prompt_ids = tokenizer(build_prompt(context, question), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(" " + answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(answer_ids) > max_len:
        return None  # too long: skip this example
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


def make_collate(pad_id):
    # Pad a batch on the right; padding gets label -100 and attention mask 0
    def collate(batch):
        length = max(len(ex["input_ids"]) for ex in batch)
        input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), length), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), length), dtype=torch.long)
        for i, ex in enumerate(batch):
            n = len(ex["input_ids"])
            input_ids[i, :n] = torch.tensor(ex["input_ids"])
            labels[i, :n] = torch.tensor(ex["labels"])
            attention_mask[i, :n] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
    return collate


def get_squad_loaders(tokenizer, n_train=4000, n_eval=200, max_len=384, batch_size=8):
    # Train and test data loaders for SQuAD (rajpurkar/squad), as asked in the Module 9 activity
    squad = load_dataset("rajpurkar/squad")
    train_raw = squad["train"].shuffle(seed=42).select(range(n_train))
    eval_raw = squad["validation"].shuffle(seed=42).select(range(n_eval))

    def encode_split(rows):
        encoded = []
        for row in rows:
            ex = encode_example(tokenizer, row["context"], row["question"], row["answers"]["text"][0], max_len)
            if ex is not None:
                encoded.append(ex)
        return encoded

    train_data = encode_split(train_raw)
    eval_data = encode_split(eval_raw)
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate)
    eval_loader = DataLoader(eval_data, batch_size=batch_size, shuffle=False, collate_fn=collate)
    return train_loader, eval_loader, eval_raw

# ---------------------------------------------------------------
# Assignment 5: answer format for RL post-training
# ---------------------------------------------------------------
FORMAT_START = "That is a great question!"
FORMAT_END = "Let me know if you have any other questions."


def format_answer(answer):
    # The response format the model should learn
    return f"{FORMAT_START} The answer is {answer}. {FORMAT_END}"


def get_format_warmup_loader(tokenizer, n_examples=64, max_len=256, batch_size=4, seed=0):
    # Small "cold start" set (as in the SFT -> RL pipeline from the Module 11 slides):
    # a few SQuAD examples written in the format, so the model sometimes produces it before RL
    squad = load_dataset("rajpurkar/squad")
    rows = squad["train"].shuffle(seed=seed).select(range(2 * n_examples))  # extra rows: some are too long
    data = []
    for row in rows:
        ex = encode_example(tokenizer, row["context"], row["question"],
                            format_answer(row["answers"]["text"][0]), max_len)
        if ex is not None:
            data.append(ex)
        if len(data) == n_examples:
            break
    return DataLoader(data, batch_size=batch_size, shuffle=True, collate_fn=make_collate(tokenizer.pad_token_id))


def get_squad_prompts(tokenizer, split="train", n=300, max_len=256, seed=1):
    # Questions for RL: only the prompt and the true answers (no target text, the model explores by itself)
    squad = load_dataset("rajpurkar/squad")
    rows = squad[split].shuffle(seed=seed).select(range(2 * n))
    prompts = []
    for row in rows:
        prompt = build_prompt(row["context"], row["question"])
        if len(tokenizer(prompt)["input_ids"]) <= max_len - 48:  # leave room for the generated answer
            prompts.append({"prompt": prompt, "answers": list(row["answers"]["text"])})
        if len(prompts) == n:
            break
    return prompts