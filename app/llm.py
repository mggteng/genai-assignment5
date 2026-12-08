"""Model loading and text generation for the API."""

import logging
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.common import BASE_MODEL, format_prompt, get_device

logger = logging.getLogger(__name__)


class LLM:
    def __init__(self, path: str, device: torch.device | None = None):
        self.device = device or get_device()
        self.source = path
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForCausalLM.from_pretrained(path)
        except Exception as err:  # folder missing and not a Hub id
            logger.warning("Could not load %s (%s). Falling back to %s", path, err, BASE_MODEL)
            self.source = BASE_MODEL
            self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
            self.model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.to(self.device).eval()

    @torch.no_grad()
    def _generate(self, prompt: str, max_new_tokens: int, temperature: float) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            repetition_penalty=1.2,
        )
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kwargs.update(do_sample=False)
        out = self.model.generate(**inputs, **kwargs)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def continue_text(self, start_word: str, length: int, temperature: float = 0.8) -> str:
        """Module 9 style: continue from a start word for `length` tokens."""
        return start_word + " " + self._generate(start_word, length, temperature)

    def answer(self, question: str, max_new_tokens: int = 120, temperature: float = 0.7) -> str:
        """Answer a question using the Nectar 'Human/Assistant' prompt format."""
        return self._generate(format_prompt(question), max_new_tokens, temperature)


_cache: dict[str, LLM] = {}


def get_llm(path: str) -> LLM:
    if path not in _cache:
        _cache[path] = LLM(path)
    return _cache[path]
