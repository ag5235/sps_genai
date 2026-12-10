# Use an official Python runtime as a parent image
FROM python:3.12-slim-bookworm

# The installer requires curl (and certificates) to download the release archive
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates

# Download the latest installer
ADD https://astral.sh/uv/install.sh /uv-installer.sh

# Run the installer then remove it
RUN sh /uv-installer.sh && rm /uv-installer.sh

# Ensure the installed binary is on the `PATH`
ENV PATH="/root/.local/bin/:$PATH"

# Set the working directory
WORKDIR /code

# Copy the pyproject.toml and uv.lock files
COPY pyproject.toml uv.lock .python-version /code/

# Install dependencies using uv
RUN uv sync --frozen

# Download the fine-tuned GPT-2 models (Module 9 activity and Assignment 5) from Hugging Face
# at build time, so the first API request does not have to wait for the download
RUN uv run hf download arnav-goenka/gpt2-squad && \
    uv run hf download arnav-goenka/gpt2-squad-rl

# Copy the application code
COPY ./app /code/app
COPY main.py /code/
COPY ./helper_lib /code/helper_lib
COPY ./models /code/models

# Command to run the application
CMD ["uv", "run", "fastapi", "run", "main.py", "--port", "80"]