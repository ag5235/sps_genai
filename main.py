from typing import Union
from fastapi import FastAPI
from pydantic import BaseModel
from app.bigram_model import BigramModel
from app.embedding_model import calculate_embedding, calculate_similarity
from fastapi import UploadFile, File
from app.classifier_model import CNNClassifier
from fastapi import Response, Query
from app.gan_model import DigitGenerator
from app.image_generators import DiffusionImageGenerator, EnergyImageGenerator
from app.llm_model import LLMGenerator

app = FastAPI()

# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. \
It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

bigram_model = BigramModel(corpus)

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

class EmbeddingRequest(BaseModel):
    word: str

class SimilarityRequest(BaseModel):
    word1: str
    word2: str

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}

@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    embedding = calculate_embedding(request.word)
    return {"word": request.word, "embedding": embedding.tolist()}

@app.post("/similarity")
def get_similarity(request: SimilarityRequest):
    similarity = calculate_similarity(request.word1, request.word2)
    return {"word1": request.word1, "word2": request.word2, "similarity": float(similarity)}



# Assignment 2: CIFAR-10 image classifier
classifier = None


@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    global classifier
    if classifier is None:
        classifier = CNNClassifier()
    image_bytes = await file.read()
    return classifier.predict(image_bytes)


# Assignment 3: GAN handwritten digit generator (MNIST)
digit_generator = None


@app.get("/generate_digits")
def generate_digits(num_samples: int = Query(16, ge=1, le=64), seed: Union[int, None] = None):
    global digit_generator
    if digit_generator is None:
        digit_generator = DigitGenerator()
    png_bytes = digit_generator.generate(num_samples, seed)
    return Response(content=png_bytes, media_type="image/png")


# Assignment 4: Diffusion and Energy-Based image generators (CIFAR-10)
diffusion_generator = None
ebm_generator = None


@app.get("/generate_diffusion")
def generate_diffusion(num_samples: int = Query(8, ge=1, le=32),
                       diffusion_steps: int = Query(50, ge=1, le=200),
                       seed: Union[int, None] = None):
    global diffusion_generator
    if diffusion_generator is None:
        diffusion_generator = DiffusionImageGenerator()
    png_bytes = diffusion_generator.generate(num_samples, diffusion_steps, seed)
    return Response(content=png_bytes, media_type="image/png")


@app.get("/generate_ebm")
def generate_ebm(num_samples: int = Query(8, ge=1, le=32),
                 langevin_steps: int = Query(256, ge=1, le=1000),
                 seed: Union[int, None] = None):
    global ebm_generator
    if ebm_generator is None:
        ebm_generator = EnergyImageGenerator()
    png_bytes = ebm_generator.generate(num_samples, steps=langevin_steps, seed=seed)
    return Response(content=png_bytes, media_type="image/png")

# ---------------------------------------------------------------
# Module 9 Class Activity: GPT-2 fine-tuned on SQuAD (question answering)
# ---------------------------------------------------------------
class LLMRequest(BaseModel):
    question: str
    context: str = ""          # optional passage the answer should come from (SQuAD style)
    max_new_tokens: int = 50

llm_generator = None  # loaded on the first request (downloads the model from Hugging Face)

@app.post("/generate_with_llm")
def generate_with_llm(request: LLMRequest):
    global llm_generator
    if llm_generator is None:
        llm_generator = LLMGenerator("arnav-goenka/gpt2-squad")
    generated_text = llm_generator.generate(request.question, request.context, request.max_new_tokens)
    return {"generated_text": generated_text}

# ---------------------------------------------------------------
# Assignment 5: the same GPT-2 after RL post-training (answers in a fixed format)
# ---------------------------------------------------------------
class RLRequest(BaseModel):
    question: str
    context: str = ""
    max_new_tokens: int = 60   # room for the opening and closing sentences

rl_generator = None  # loaded on the first request (downloads the model from Hugging Face)

@app.post("/generate_with_rl")
def generate_with_rl(request: RLRequest):
    global rl_generator
    if rl_generator is None:
        rl_generator = LLMGenerator("arnav-goenka/gpt2-squad-rl")
    generated_text = rl_generator.generate(request.question, request.context, request.max_new_tokens)
    return {"generated_text": generated_text}