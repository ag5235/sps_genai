import torch
from tqdm import tqdm
from .checkpoints import save_checkpoint
from .evaluator import evaluate_model


def train_model(model, train_loader, val_loader, criterion, optimizer, device='cpu', epochs=10, checkpoint_dir='checkpoints'):
    model = model.to(device)
    best_accuracy = 0.0

    for epoch in range(epochs):
        running_loss = 0.0
        running_correct, running_total = 0, 0

        model.train()
        train_loader_with_progress = tqdm(iterable=train_loader, ncols=120, desc=f'Epoch {epoch+1}/{epochs}')
        for batch_number, (inputs, labels) in enumerate(train_loader_with_progress):
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # log data for tracking
            running_correct += (predicted == labels).sum().item()
            running_total += labels.size(0)
            running_loss += loss.item()

            if batch_number % 100 == 99:
                train_loader_with_progress.set_postfix({'avg accuracy': f'{running_correct/running_total:.3f}', 'avg loss': f'{running_loss/(batch_number+1):.4f}'})

        # Training metrics for this epoch
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = 100 * running_correct / running_total

        # Validation metrics for this epoch
        val_loss, val_accuracy = evaluate_model(model, val_loader, criterion, device)

        print(f"Epoch {epoch+1}: Train Loss={epoch_loss:.4f}, Train Acc={epoch_accuracy:.2f}% | Val Loss={val_loss:.4f}, Val Acc={val_accuracy:.2f}%")

        # Save checkpoint every epoch
        checkpoint_path = save_checkpoint(model, optimizer, epoch + 1, val_loss, val_accuracy, checkpoint_dir)
        print(f"Checkpoint saved: {checkpoint_path}")

        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            save_checkpoint(model, optimizer, epoch + 1, val_loss, val_accuracy, checkpoint_dir=f'{checkpoint_dir}/best')
            print(f"New best model saved! Val Accuracy: {val_accuracy:.2f}%")

    print("Finished Training")
    return model

def train_gan(model, data_loader, criterion, optimizer, device='cpu', epochs=10):
    # optimizer is a pair: (generator optimizer, discriminator optimizer)
    opt_gen, opt_disc = optimizer
    generator = model.generator.to(device)
    discriminator = model.discriminator.to(device)
    z_dim = model.z_dim

    for epoch in range(epochs):
        generator.train()
        discriminator.train()
        loader_with_progress = tqdm(iterable=data_loader, ncols=120, desc=f'Epoch {epoch+1}/{epochs}')
        for real_images, _ in loader_with_progress:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)
            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # 1. Train the discriminator: push D(real) toward 1 and D(fake) toward 0
            noise = torch.randn(batch_size, z_dim, device=device)
            fake_images = generator(noise)
            loss_disc_real = criterion(discriminator(real_images), real_labels)
            loss_disc_fake = criterion(discriminator(fake_images.detach()), fake_labels)
            loss_disc = (loss_disc_real + loss_disc_fake) / 2
            opt_disc.zero_grad()
            loss_disc.backward()
            opt_disc.step()

            # 2. Train the generator: label fakes as real (non-saturating loss, slide 10)
            loss_gen = criterion(discriminator(fake_images), real_labels)
            opt_gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()

            loader_with_progress.set_postfix({'D loss': f'{loss_disc.item():.4f}', 'G loss': f'{loss_gen.item():.4f}'})

        print(f"Epoch {epoch+1}: D loss={loss_disc.item():.4f}, G loss={loss_gen.item():.4f}")

    print("Finished Training")
    return model




# ---------------------------------------------------------------
# Assignment 4: Diffusion and Energy-Based model training (Module 8)
# ---------------------------------------------------------------
import os
import random
import numpy as np
from .generator import langevin_sampling


def train_diffusion(model, data_loader, criterion, optimizer, device='cpu', epochs=10, val_loader=None, checkpoint_dir='checkpoints'):
    # Training loop from Module 8 Practical 2 (train_diffusion)
    os.makedirs(checkpoint_dir, exist_ok=True)
    model = model.to(device)

    for epoch in range(epochs):
        model.train()
        train_losses = []
        loader_with_progress = tqdm(data_loader, ncols=120, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for images, _ in loader_with_progress:
            images = images.to(device)
            loss = model.train_step(images, optimizer, criterion)
            train_losses.append(loss)
            loader_with_progress.set_postfix(loss=f'{loss:.4f}')
        avg_train_loss = sum(train_losses) / len(train_losses)

        # Validation loss with the EMA network
        message = f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}"
        if val_loader is not None:
            model.eval()
            val_losses = [model.test_step(images.to(device), criterion) for images, _ in val_loader]
            message += f" | Val Loss={sum(val_losses) / len(val_losses):.4f}"
        print(message)

        # Save a checkpoint every epoch
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'diffusion_epoch_{epoch+1:03d}.pth'))

    print("Finished Training")
    return model


class Buffer:
    # Replay buffer of fake images from Module 8 Practical 1
    def __init__(self, model, device, num_channels=3, image_size=32, batch_size=128):
        self.model = model
        self.device = device
        self.shape = (num_channels, image_size, image_size)
        self.batch_size = batch_size
        # Start with random images in [-1, 1]
        self.examples = [torch.rand((1, *self.shape), device=device) * 2 - 1 for _ in range(batch_size)]

    def sample_new_exmps(self, steps, step_size, noise):
        # About 5% brand-new random images, the rest continued from the buffer
        n_new = np.random.binomial(self.batch_size, 0.05)
        new_rand_imgs = torch.rand((n_new, *self.shape), device=self.device) * 2 - 1
        old_imgs = torch.cat(random.choices(self.examples, k=self.batch_size - n_new), dim=0)
        inp_imgs = torch.cat([new_rand_imgs, old_imgs], dim=0)

        # Run Langevin dynamics to lower their energy
        new_imgs = langevin_sampling(self.model, inp_imgs, steps, step_size, noise)

        # Add the new images to the front of the buffer (keep at most 8192)
        self.examples = list(torch.split(new_imgs, 1, dim=0)) + self.examples
        self.examples = self.examples[:8192]
        return new_imgs


def train_ebm(model, data_loader, optimizer, device='cpu', epochs=10, alpha=0.1, steps=60, step_size=10, noise=0.005):
    # Training loop from Module 8 Practical 1 (EBM.train_step)
    model = model.to(device)
    buffer = Buffer(model, device)

    for epoch in range(epochs):
        totals = {"loss": 0.0, "cdiv": 0.0, "real": 0.0, "fake": 0.0}
        loader_with_progress = tqdm(data_loader, ncols=120, desc=f'Epoch {epoch+1}/{epochs}')
        for real_imgs, _ in loader_with_progress:
            real_imgs = real_imgs.to(device)
            real_imgs = (real_imgs + torch.randn_like(real_imgs) * noise).clamp(-1.0, 1.0)

            # Negative phase: fake images from Langevin sampling
            fake_imgs = buffer.sample_new_exmps(steps=steps, step_size=step_size, noise=noise)

            # Energy of real and fake images in one pass
            inp_imgs = torch.cat([real_imgs, fake_imgs], dim=0).detach()
            out_scores = model(inp_imgs)
            real_out, fake_out = torch.split(out_scores, [real_imgs.size(0), fake_imgs.size(0)], dim=0)

            # Contrastive divergence: lower energy on real, raise it on fake (+ regularization)
            cdiv_loss = real_out.mean() - fake_out.mean()
            reg_loss = alpha * (real_out.pow(2).mean() + fake_out.pow(2).mean())
            loss = cdiv_loss + reg_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()

            totals["loss"] += loss.item()
            totals["cdiv"] += cdiv_loss.item()
            totals["real"] += real_out.mean().item()
            totals["fake"] += fake_out.mean().item()
            loader_with_progress.set_postfix(cdiv=f'{cdiv_loss.item():.4f}')

        n = len(data_loader)
        print(f"Epoch {epoch+1}: " + ", ".join(f"{k}={v / n:.4f}" for k, v in totals.items()))

    print("Finished Training")
    return model


# ---------------------------------------------------------------
# Module 9 Class Activity / Assignment 5: fine-tuning a Hugging Face causal LM
# (training loop from Module 9 Practical 2, train_causal_lm)
# ---------------------------------------------------------------
import math
from transformers import get_linear_schedule_with_warmup


def evaluate_llm(model, data_loader, device='cpu'):
    # Average loss on the answer tokens and its perplexity (exp of the loss)
    model.eval()
    total_loss, n_batches = 0.0, 0
    with torch.no_grad():
        for batch in data_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            total_loss += model(**batch).loss.item()
            n_batches += 1
    avg_loss = total_loss / n_batches
    return avg_loss, math.exp(avg_loss)


def train_llm(model, train_loader, eval_loader, device='cpu', epochs=1, lr=5e-5):
    # The Hugging Face model computes the loss itself when we pass "labels" (prompt tokens are -100)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)

    loss_before, ppl_before = evaluate_llm(model, eval_loader, device)
    print(f"Before fine-tuning: eval loss {loss_before:.3f}, perplexity {ppl_before:.1f}")

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, ncols=120, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_number, batch in enumerate(progress):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            if batch_number % 20 == 0:
                progress.set_postfix(loss=f"{running_loss / (batch_number + 1):.3f}")

        eval_loss, eval_ppl = evaluate_llm(model, eval_loader, device)
        print(f"Epoch {epoch+1}: train loss {running_loss / len(train_loader):.3f}, "
              f"eval loss {eval_loss:.3f}, perplexity {eval_ppl:.1f}")
    return model


# ---------------------------------------------------------------
# Assignment 5: RL post-training with REINFORCE (Module 11 Practical 1)
# and a group-relative baseline (GRPO advantage, Module 11 Practical 2)
# ---------------------------------------------------------------
from .evaluator import format_reward


def group_advantages(rewards):
    # Compare each answer with the other answers to the same question (GRPO-style advantage).
    # If all answers get the same reward, every advantage is 0: no contrast, no signal.
    r = torch.tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std() + 1e-6)


def completion_log_probs(model, sequences, prompt_len, eos_id):
    # Sum of log-probabilities of the generated tokens (the "actions" the policy took)
    completion = sequences[:, prompt_len:]
    is_eos = (completion == eos_id).long()
    # Keep tokens up to and including the first end-of-text token; the rest is padding
    mask = ((is_eos.cumsum(dim=1) - is_eos) == 0).float()
    logits = model(sequences).logits[:, prompt_len - 1:-1, :]
    logp = torch.log_softmax(logits, dim=-1).gather(-1, completion.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(dim=1)


def train_rl(model, tokenizer, prompts, device='cpu', steps=150, group_size=4, lr=1e-5,
             max_new_tokens=48, temperature=1.0):
    model = model.to(device)
    model.eval()  # dropout off, so the log-probs match the policy that sampled the answers
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    reward_history = []

    progress = tqdm(range(steps), ncols=120, desc="RL")
    for step in progress:
        item = prompts[step % len(prompts)]
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        # 1. Episodes: the current policy samples a group of answers to the same question
        with torch.no_grad():
            sequences = model.generate(**inputs, do_sample=True, temperature=temperature, top_k=50,
                                       max_new_tokens=max_new_tokens, num_return_sequences=group_size,
                                       pad_token_id=tokenizer.eos_token_id)
        texts = tokenizer.batch_decode(sequences[:, prompt_len:], skip_special_tokens=True)

        # 2. Rewards from our rules, turned into advantages
        rewards = [format_reward(t, item["answers"]) for t in texts]
        reward_history.append(sum(rewards) / len(rewards))
        advantages = group_advantages(rewards).to(device)
        if advantages.abs().sum() == 0:
            continue  # all answers scored the same: nothing to learn from this question

        # 3. Policy gradient: loss = -(log-prob x advantage), as in Module 11 compute_loss.
        #    We use the log-probs of all generated tokens of every answer (the class code
        #    passes only the last step's logp instead of the whole batch).
        logp = completion_log_probs(model, sequences, prompt_len, tokenizer.eos_token_id)
        loss = -(advantages * logp).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        recent = reward_history[-20:]
        progress.set_postfix(avg_reward=f"{sum(recent) / len(recent):.2f}")
    return model, reward_history