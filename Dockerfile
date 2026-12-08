FROM python:3.11-slim

WORKDIR /code
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/code/.cache/huggingface

# CPU-only PyTorch keeps the image small
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY app ./app
# Trained models, if present locally. If this folder is empty, set SFT_MODEL_PATH and
# RL_MODEL_PATH to HuggingFace Hub repo ids (see README); otherwise base GPT-2 is used.
COPY models ./models

# Defaults: local folders. Override at build time, e.g.
#   docker build --build-arg RL_MODEL_PATH=your-hf-username/gpt2-nectar-rl -t genai-a5 .
ARG SFT_MODEL_PATH=models/gpt2-nectar-sft
ARG RL_MODEL_PATH=models/gpt2-nectar-rl
ENV SFT_MODEL_PATH=${SFT_MODEL_PATH} RL_MODEL_PATH=${RL_MODEL_PATH}

EXPOSE 80
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]
