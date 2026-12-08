"""Shared helpers for training scripts and the API."""

import os

import torch

BASE_MODEL = "openai-community/gpt2"

# Local folders written by the training scripts. Each can be overridden with an
# environment variable that points to another folder or to a HuggingFace Hub repo id.
SFT_MODEL_PATH = os.getenv("SFT_MODEL_PATH", "models/gpt2-nectar-sft")
RL_MODEL_PATH = os.getenv("RL_MODEL_PATH", "models/gpt2-nectar-rl")


def get_device() -> torch.device:
    # Same device selection as the class notebooks
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def format_prompt(question: str) -> str:
    """Nectar prompt format: '\\n\\nHuman: ...\\n\\nAssistant:'."""
    question = question.strip()
    if "Human:" in question and question.rstrip().endswith("Assistant:"):
        return question
    return f"\n\nHuman: {question}\n\nAssistant:"
