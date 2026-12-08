"""Build a tiny, randomly initialized GPT-2 with a word-level tokenizer.

Used only to test the code without downloading GPT-2:
    python -m tests.make_tiny_model /tmp/tiny-gpt2
"""

import re
import sys

from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from app.rewards import CLOSING, OPENING
from training.prompts import EVAL_QUESTIONS, TRAIN_QUESTIONS


def build(out_dir: str):
    text = " ".join(TRAIN_QUESTIONS + EVAL_QUESTIONS + [OPENING, CLOSING, "Human Assistant"])
    words = sorted(set(re.findall(r"\w+|[^\w\s]", text)) | set(re.findall(r"\w+", text.lower())))
    vocab = {"<|endoftext|>": 0, "[UNK]": 1}
    for w in words:
        vocab.setdefault(w, len(vocab))

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.WordPiece(prefix="##")  # joins words with spaces
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|endoftext|>", bos_token="<|endoftext|>",
        unk_token="[UNK]", pad_token="<|endoftext|>",
    )
    config = GPT2Config(
        vocab_size=len(vocab), n_positions=256, n_embd=64, n_layer=2, n_head=2,
        bos_token_id=0, eos_token_id=0,
    )
    model = GPT2LMHeadModel(config)
    model.save_pretrained(out_dir)
    hf_tok.save_pretrained(out_dir)
    print(f"Tiny model with vocab {len(vocab)} saved to {out_dir}")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-gpt2")
