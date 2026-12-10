# sps_genai

FastAPI project for the Applied Generative AI course (Columbia SPS).
Arnav Goenka (ag5235)

- **Assignment 1:** bigram text generation and spaCy word embeddings (`/generate`, `/embedding`, `/similarity`)
- **Assignment 2:** CNN image classifier trained on CIFAR-10 (`/classify`)
- **Assignment 3:** GAN that generates handwritten digits, trained on MNIST (`/generate_digits`)
- **Assignment 4:** Diffusion model and Energy-Based model that generate images, trained on CIFAR-10 (`/generate_diffusion`, `/generate_ebm`)
- **Module 9 Class Activity:** GPT-2 fine-tuned on SQuAD for question answering (`/generate_with_llm`)
- **Assignment 5:** the Module 9 model post-trained with reinforcement learning to answer in a fixed format (`/generate_with_rl`)

## Run with Docker

```bash
docker build -t sps-genai .
docker run -p 8000:80 sps-genai
```

Then open http://127.0.0.1:8000/docs

The build downloads the two fine-tuned GPT-2 models from Hugging Face ([arnav-goenka/gpt2-squad](https://huggingface.co/arnav-goenka/gpt2-squad), [arnav-goenka/gpt2-squad-rl](https://huggingface.co/arnav-goenka/gpt2-squad-rl)), so it needs an internet connection. The model files (about 500 MB each) are too large for GitHub, so they are hosted on Hugging Face and loaded with `from_pretrained`, the same way the class loads `openai-community/gpt2`.

## Test the language models — Module 9 Class Activity and Assignment 5

In `/docs`, open the endpoint, click **Try it out**, paste the request body and click **Execute**. The first request takes a few seconds while the model loads.

Both endpoints take the same request body:

```json
{
  "question": "When was Columbia University founded?",
  "context": "Columbia University was founded in 1754 as King's College by royal charter of King George II of England."
}
```

- `question` (required): the question to answer
- `context` (optional): a passage that contains the answer (SQuAD style)
- `max_new_tokens` (optional): maximum length of the answer (default 50 for `/generate_with_llm`, 60 for `/generate_with_rl`)

| Endpoint | Model | Example response |
|---|---|---|
| `POST /generate_with_llm` | GPT-2 fine-tuned on SQuAD (Module 9) | `"1754"` |
| `POST /generate_with_rl` | Same model after RL post-training (Assignment 5) | `"That is a great question! The answer is 1754. Let me know if you have any other questions."` |

```bash
curl -X POST http://127.0.0.1:8000/generate_with_rl \
  -H "Content-Type: application/json" \
  -d '{"question": "When was Columbia University founded?", "context": "Columbia University was founded in 1754 as King'"'"'s College."}'
```

## Test the image generators — Assignment 4

Both endpoints return a PNG image with a grid of generated CIFAR-10-style images. In `/docs`, open the endpoint, click **Try it out**, then **Execute**. Generation runs on the CPU and takes a few seconds.

**Diffusion model: `GET /generate_diffusion`**
- `num_samples` (optional, 1–32, default 8): how many images to generate
- `diffusion_steps` (optional, 1–200, default 50): number of reverse-diffusion (denoising) steps
- `seed` (optional): the same seed always gives the same images

```
http://127.0.0.1:8000/generate_diffusion?num_samples=8&diffusion_steps=50&seed=42
```

**Energy-Based model: `GET /generate_ebm`**
- `num_samples` (optional, 1–32, default 8): how many images to generate
- `langevin_steps` (optional, 1–1000, default 256): number of Langevin dynamics steps
- `seed` (optional): the same seed always gives the same images

```
http://127.0.0.1:8000/generate_ebm?num_samples=8&langevin_steps=256&seed=42
```

Example outputs from the trained models: `diffusion_samples.png`, `ebm_samples.png`

## Test the GAN digit generator (`/generate_digits`) — Assignment 3

In `/docs`, open **GET /generate_digits**, click **Try it out**, and click **Execute**.

```
http://127.0.0.1:8000/generate_digits?num_samples=16&seed=42
```

Example output: `gan_samples.png`

## Test the image classifier (`/classify`) — Assignment 2

In `/docs`, open **POST /classify**, click **Try it out**, upload an image (e.g. `sample_images/0_cat.png`) and click **Execute**.

```bash
curl -X POST http://127.0.0.1:8000/classify -F "file=@sample_images/0_cat.png"
```

## RL post-training (Assignment 5)

The Module 9 model is post-trained with reinforcement learning so that every answer **starts with "That is a great question!"** and **ends with "Let me know if you have any other questions."**

- **Algorithm:** REINFORCE policy gradient from Module 11 Practical 1 (`loss = -(log-prob × weight)`), with a group-relative baseline (the GRPO advantage from Module 11 Practical 2): for each question the model samples 4 answers, and each answer's advantage is its reward minus the group mean, divided by the group standard deviation. The log-probabilities of all generated tokens are used (`train_rl` in `helper_lib/trainer.py`).
- **RL setup:** policy = the GPT-2 model, state = the prompt (context + question), action = the next generated token, episode = one full answer.
- **Reward:** rule-based, with no human labels (`format_reward` in `helper_lib/evaluator.py`): +1 for the correct opening, +1 for the correct closing, +1 if the answer still contains the true SQuAD answer (maximum 3). The correctness term stops the model from dropping the actual answer while it learns the format.
- **Cold start:** the SQuAD model never produces the format by chance, so every answer would get the same reward and RL would have no signal. A short warm-up on 128 SQuAD examples written in the format (2 epochs) comes first, as in the SFT → RL pipeline from the Module 11 slides.
- **Settings:** 150 RL steps, 4 sampled answers per question (temperature 1.0, top-k 50), AdamW (lr = 1e-5), gradient clipping (max norm 1.0)
- **Result:** the average reward rose from 2.16 to 2.45 (out of 3) during RL. On 40 held-out SQuAD questions:

| Stage | Full format (greedy) | Full format (sampled) | Answer correct (greedy) |
|---|---|---|---|
| SQuAD model (Module 9) | 0% | — | 45% |
| After warm-up | 97.5% | 87.5% | 45% |
| After RL | 95% | 95% | 47.5% |

The warm-up teaches the model what the format looks like; RL makes it use the format more reliably (87.5% → 95% for sampled answers). All numbers and the reward history are in `rl_training_log.json`.

**SQuAD Exact Match and F1** (official metrics from Module 9 Practical 2, same 100 held-out questions, greedy decoding; `evaluate_llms.py`):

| Model | EM (%) | F1 (%) |
|---|---|---|
| Base GPT-2 | 1.0 | 11.9 |
| Fine-tuned on SQuAD (Module 9) | 51.0 | 61.1 |
| After RL, raw text (with format sentences) | 0.0 | 13.3 |
| After RL, answer only (format sentences removed) | 42.0 | 57.0 |

Fine-tuning turns base GPT-2 into a question-answering model. The raw RL output scores low only because the format sentences are not part of the reference answer; scoring the answer part shows a small drop (F1 61.1 → 57.0) as the cost of learning the format. Results are saved in `squad_eval_results.json`.

```bash
uv run python evaluate_llms.py
```

```bash
uv run python train_rl.py
```

## GPT-2 fine-tuned on SQuAD (Module 9 Class Activity)

Based on the Module 9 LLM Fine-Tuning Activity and Module 9 Practical 2.

- **Base model:** `openai-community/gpt2` (124M parameters), loaded with Hugging Face `transformers`
- **Data:** SQuAD (`rajpurkar/squad`) in the template `Context: … Question: … Answer: …`; the loss is computed only on the answer tokens (prompt labels = -100)
- **Settings:** AdamW (lr = 5e-5) with linear warmup, gradient clipping (max norm 1.0), 1 epoch, 2,000 training examples (examples longer than 256 tokens skipped), batch size 4. These are lighter than the class notebook's GPU settings (4,000 examples, 384 tokens) so that training fits on a 16 GB laptop.
- **Result:** answer perplexity on held-out questions fell from 82.8 to 2.3

```bash
uv run python train_llm.py
```

## Diffusion model (Assignment 4)

Based on Module 8 Practical 2. Defined as `UNet` and `DiffusionModel` in `helper_lib/model.py`.

- **Network:** UNet with sinusoidal noise embedding, 3 down blocks (32 → 16 → 8 → 4), 2 middle residual blocks, 3 up blocks with skip connections
- **Training:** the network predicts the noise added to an image (L1 loss), with an offset cosine diffusion schedule and continuous diffusion times
- **Generation:** reverse diffusion from standard normal noise, using an exponential moving average (EMA) copy of the network
- **Settings:** AdamW (lr = 0.001, weight decay = 0.0001), batch size 64, gradient clipping (max norm 1.0), EMA decay 0.8
- **Training:** 10 epochs; the checkpoint with the lowest validation loss (epoch 6, val L1 = 0.1625) is used
- Weights and normalization statistics saved to `models/diffusion_cifar10.pth`

```bash
uv run python train_diffusion.py
```

## Energy-Based model (Assignment 4)

Based on Module 8 Practical 1. Defined as `EnergyModel` in `helper_lib/model.py`.

- **Network:** CNN with swish activations (32 → 16 → 8 → 4 → 2), outputting one energy value per image
- **Training:** contrastive divergence (lower the energy of real images, raise it for generated ones) plus a regularization term (alpha = 0.1); generated images come from Langevin dynamics with a replay buffer (60 steps, step size 10, noise 0.005)
- **Generation:** 256 Langevin steps from uniform noise in [-1, 1]
- **Settings:** Adam (lr = 0.0001, betas = (0.0, 0.999)), batch size 128, gradient clipping (max norm 0.1), 10 epochs
- Weights saved to `models/ebm_cifar10.pth`

```bash
uv run python train_ebm.py
```

## GAN (Assignment 3)

Defined as `Generator`, `Discriminator` and `GAN` in `helper_lib/model.py`. Generator: noise (100) → fully connected → 128 × 7 × 7 → ConvTranspose2D + BatchNorm + ReLU → 64 × 14 × 14 → ConvTranspose2D + Tanh → 1 × 28 × 28. Discriminator: Conv2D + LeakyReLU → Conv2D + BatchNorm + LeakyReLU → Linear + Sigmoid. Trained on MNIST for 20 epochs with BCE loss and Adam (lr = 0.0002, betas = (0.5, 0.999)).

```bash
uv run python train_gan.py
```

## CNN classifier (Assignment 2)

Defined as `AssignmentCNN` in `helper_lib/model.py`: two Conv2D + ReLU + MaxPool blocks (64×64 input), then fully connected layers (100 → 10). Trained on CIFAR-10 (resized to 64×64) for 10 epochs. **Test accuracy: 63.99%.**

```bash
uv run python train_cnn.py
```

## Project structure

```
app/                  API model code
  bigram_model.py       Assignment 1: bigram text generation
  embedding_model.py    Assignment 1: spaCy word embeddings
  classifier_model.py   Assignment 2: loads the CNN and classifies images
  gan_model.py          Assignment 3: loads the GAN generator and creates digit images
  image_generators.py   Assignment 4: loads the diffusion and energy models and generates images
  llm_model.py          Module 9 / Assignment 5: loads a fine-tuned GPT-2 from Hugging Face and answers questions
helper_lib/           Reusable neural network code (Module 4, 6, 8, 9 and 11 class activities)
  model.py              Architectures (FCNN, CNN, EnhancedCNN, AssignmentCNN, GAN, EBM, Diffusion)
  data_loader.py        CIFAR-10, MNIST and SQuAD data loaders; answer format for RL
  trainer.py            Training loops (classifier, GAN, diffusion, energy model, LLM fine-tuning, RL)
  evaluator.py          Loss and accuracy evaluation; RL reward and format evaluation
  checkpoints.py        Save and load training checkpoints
  generator.py          Sampling for the GAN, diffusion and energy models (incl. Langevin dynamics)
  utils.py              Device selection, save and load model weights
models/               Trained model weights (the GPT-2 models are on Hugging Face)
sample_images/        Example CIFAR-10 test images for trying /classify
*_samples.png         Images generated by the trained GAN, diffusion and energy models
rl_training_log.json  Format rates and reward history from the RL post-training
squad_eval_results.json  EM / F1 results from evaluate_llms.py
train_cnn.py          Trains the Assignment 2 CNN
train_gan.py          Trains the Assignment 3 GAN
train_diffusion.py    Trains the Assignment 4 diffusion model
train_ebm.py          Trains the Assignment 4 energy model
train_llm.py          Fine-tunes GPT-2 on SQuAD (Module 9 Class Activity)
train_rl.py           RL post-training of the fine-tuned GPT-2 (Assignment 5)
evaluate_llms.py      Exact Match / F1 comparison of base, fine-tuned and RL models (Module 9 Practical 2 metrics)
main.py               FastAPI app with all endpoints
Dockerfile            Container setup
```

## Run locally without Docker

```bash
uv sync
uv run fastapi dev main.py
```