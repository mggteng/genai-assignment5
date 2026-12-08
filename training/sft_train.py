"""Module 9 Class Activity: fine-tune GPT-2 for question answering on Nectar.

This produces the "Module 9 model" that Assignment 5 post-trains with RL.

    python -m training.sft_train                      # defaults (about 15-30 min on a laptop)
    python -m training.sft_train --num_examples 2000 --epochs 1   # quicker run
"""

import argparse
import random

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.common import BASE_MODEL, SFT_MODEL_PATH, get_device


# ---------------------------------------------------------------------------
# 1. Prepare the data
# ---------------------------------------------------------------------------
def load_nectar_pairs(num_examples: int, max_chars: int = 1500, seed: int = 42):
    """Stream Nectar and keep single-turn prompts with their top-ranked answer."""
    from datasets import load_dataset

    stream = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)
    pairs = []
    for row in stream:
        prompt = row["prompt"]
        if prompt.count("Human:") != 1:  # skip multi-turn conversations
            continue
        best = min(row["answers"], key=lambda a: a["rank"])["answer"].strip()
        if not best or len(prompt) + len(best) > max_chars:
            continue
        pairs.append((prompt, best))
        if len(pairs) >= num_examples:
            break
    random.Random(seed).shuffle(pairs)
    return pairs


class QADataset(Dataset):
    """Tokenizes prompt + answer. Loss is only computed on the answer tokens."""

    def __init__(self, pairs, tokenizer, max_len: int = 256):
        self.examples = []
        for prompt, answer in pairs:
            p_ids = tokenizer(prompt)["input_ids"]
            a_ids = tokenizer(" " + answer)["input_ids"] + [tokenizer.eos_token_id]
            ids = (p_ids + a_ids)[:max_len]
            labels = ([-100] * len(p_ids) + a_ids)[:max_len]
            if all(l == -100 for l in labels):
                continue
            self.examples.append((ids, labels))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def make_collate(pad_id: int):
    def collate(batch):
        max_len = max(len(ids) for ids, _ in batch)
        input_ids, labels, mask = [], [], []
        for ids, lab in batch:
            pad = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            labels.append(lab + [-100] * pad)
            mask.append([1] * len(ids) + [0] * pad)
        return (
            torch.tensor(input_ids),
            torch.tensor(labels),
            torch.tensor(mask),
        )

    return collate


# ---------------------------------------------------------------------------
# 3. Training loop (same structure as train_gpt in the Module 9 notebook)
# ---------------------------------------------------------------------------
def train_llm(model, train_loader, test_loader, optimizer, epochs, device):
    model.to(device)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, ncols=120, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch_number, (inputs, labels, mask) in enumerate(progress):
            inputs, labels, mask = inputs.to(device), labels.to(device), mask.to(device)
            optimizer.zero_grad()
            # HuggingFace computes the shifted next-token cross-entropy when labels are given
            loss = model(input_ids=inputs, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            if batch_number % 20 == 0 or batch_number == len(train_loader) - 1:
                progress.set_postfix({"avg loss": f"{total_loss / (batch_number + 1):.4f}"})

        print(f"Epoch {epoch + 1}: test loss = {evaluate(model, test_loader, device):.4f}")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    losses = []
    for inputs, labels, mask in loader:
        out = model(
            input_ids=inputs.to(device), attention_mask=mask.to(device), labels=labels.to(device)
        )
        losses.append(out.loss.item())
    return sum(losses) / max(1, len(losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default=BASE_MODEL)
    parser.add_argument("--out", default=SFT_MODEL_PATH)
    parser.add_argument("--num_examples", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max_len", type=int, default=256)
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    pairs = load_nectar_pairs(args.num_examples)
    split = int(0.9 * len(pairs))
    train_ds = QADataset(pairs[:split], tokenizer, args.max_len)
    test_ds = QADataset(pairs[split:], tokenizer, args.max_len)
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    print(f"Train examples: {len(train_ds)}, test examples: {len(test_ds)}")

    # 2. Get the "base model"
    model = AutoModelForCausalLM.from_pretrained(args.base_model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_llm(model, train_loader, test_loader, optimizer, args.epochs, device)

    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"Saved fine-tuned model to {args.out}")


if __name__ == "__main__":
    main()
