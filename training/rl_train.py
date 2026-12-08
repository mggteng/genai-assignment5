"""Assignment 5: post-train the Module 9 model with reinforcement learning.

Algorithm: the vanilla policy gradient (REINFORCE) from the Module 11 notebook
(https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html), applied to GPT-2.

RL framing (same as Module 11, but at the token level of a real LLM):
    state  = the prompt plus the tokens generated so far
    action = the next token
    policy = the fine-tuned GPT-2 (its softmax over the vocabulary)
    reward = format_reward(response), given once at the end of the episode
    episode = one full response to one question

Loss, as in Module 11:   loss = -(logp(trajectory) * weight).mean()
with weight = (R(tau) - batch mean) / batch std. Subtracting the mean (a baseline)
lowers variance without biasing the gradient; dividing by the std keeps the step
size stable and amplifies rare successful responses. An optional KL penalty keeps the model close to the
Module 9 model so it keeps answering the question instead of only writing the template.

    python -m training.rl_train                   # defaults
    python -m training.rl_train --epochs 100      # shorter run
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.common import RL_MODEL_PATH, SFT_MODEL_PATH, format_prompt, get_device
from app.rewards import format_reward
from training.prompts import TRAIN_QUESTIONS, load_nectar_questions


class Environment:
    """Text generation environment (episode = one response to one question)."""

    def __init__(self, questions, batch_size):
        self.questions = questions
        self.batch_size = batch_size

    def reset(self):
        # first observations: a batch of prompts drawn from the starting distribution
        return [format_prompt(q) for q in random.sample(self.questions, self.batch_size)]

    def step(self, responses, finished):
        # the reward only comes at the end of the episode, like in Module 11
        results = [format_reward(r, f) for r, f in zip(responses, finished)]
        rewards = [r for r, _ in results]
        info = [i for _, i in results]
        return rewards, info


class Policy:
    def __init__(self, model, ref_model, tokenizer, optimizer, device, args):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.device = device
        self.args = args

    # make action selection function (samples tokens from the policy until EOS)
    @torch.no_grad()
    def get_action(self, prompts):
        self.model.eval()
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        seq = self.model.generate(
            **enc,
            do_sample=True,
            top_k=0,
            top_p=1.0,
            temperature=self.args.temperature,
            max_new_tokens=self.args.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        actions = seq[:, prompt_len:]

        # mask: 1 for generated tokens up to and including the first EOS
        is_eos = actions == self.tokenizer.eos_token_id
        finished = is_eos.any(dim=1)
        after_eos = (is_eos.cumsum(dim=1) - is_eos.long()) > 0
        action_mask = (~after_eos).long()

        responses = []
        for row, m in zip(actions, action_mask):
            responses.append(
                self.tokenizer.decode(row[m.bool()], skip_special_tokens=True).strip()
            )
        return seq, enc["attention_mask"], action_mask, responses, finished.tolist()

    def _token_logp(self, model, seq, prompt_mask, action_mask):
        """Log-probability of each generated token under `model`, shape (B, T)."""
        full_mask = torch.cat([prompt_mask, action_mask], dim=1)
        position_ids = (full_mask.cumsum(dim=1) - 1).clamp(min=0)  # handles left padding
        logits = model(input_ids=seq, attention_mask=full_mask, position_ids=position_ids).logits
        logits = logits[:, :-1] / self.args.temperature
        logp = F.log_softmax(logits.float(), dim=-1).gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)
        prompt_len = prompt_mask.shape[1]
        return logp[:, prompt_len - 1:]

    # make loss function whose gradient, for the right data, is policy gradient
    def compute_loss(self, logp, weights):
        return -(logp * weights).mean()

    # for training policy
    def train_one_epoch(self, env):
        obs = env.reset()
        seq, prompt_mask, action_mask, responses, finished = self.get_action(obs)
        rewards, info = env.step(responses, finished)
        batch_rets = torch.tensor(rewards, dtype=torch.float32, device=self.device)

        self.model.train()
        token_logp = self._token_logp(self.model, seq, prompt_mask, action_mask)
        logp = (token_logp * action_mask).sum(dim=1)  # log pi(tau) = sum of log pi(a_t|s_t)

        # optional KL penalty to the Module 9 model (standard in RLHF)
        kl = torch.zeros_like(batch_rets)
        if self.ref_model is not None and self.args.kl_coef > 0:
            with torch.no_grad():
                ref_logp = self._token_logp(self.ref_model, seq, prompt_mask, action_mask)
            kl = ((token_logp.detach() - ref_logp) * action_mask).sum(dim=1)

        # the weight for each logprob(a|s) is R(tau), minus a baseline
        weights = batch_rets - self.args.kl_coef * kl
        if self.args.baseline:
            weights = weights - weights.mean()
            # scale by the batch std so a rare good response gets a strong push
            weights = weights / (weights.std() + 1e-6)

        self.optimizer.zero_grad()
        batch_loss = self.compute_loss(logp, weights.detach())
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        stats = {
            "loss": batch_loss.item(),
            "reward": float(np.mean(rewards)),
            "kl": kl.mean().item(),
            "opening": float(np.mean([i["opening_score"] for i in info])),
            "closing": float(np.mean([i["closing_at_end"] for i in info])),
            "correct_format": float(np.mean([i["correct_format"] for i in info])),
            "ep_len": action_mask.sum(dim=1).float().mean().item(),
        }
        return stats, responses[0]


def plot_rewards(history, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rewards = [h["reward"] for h in history]
    correct = [h["correct_format"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(rewards, alpha=0.4, label="Batch reward")
    if len(rewards) >= 20:
        smooth = np.convolve(rewards, np.ones(20) / 20, mode="valid")
        ax[0].plot(range(19, len(rewards)), smooth, label="Smoothed (20 epochs)")
    ax[0].set(xlabel="Epoch", ylabel="Reward", title="Training reward")
    ax[0].legend()
    ax[0].grid(True)
    ax[1].plot(correct, alpha=0.6)
    ax[1].set(xlabel="Epoch", ylabel="Fraction", title="Responses in the exact target format")
    ax[1].grid(True)
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=SFT_MODEL_PATH, help="Module 9 model to post-train")
    parser.add_argument("--out", default=RL_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--kl_coef", type=float, default=0.01)
    parser.add_argument("--no_baseline", dest="baseline", action="store_false")
    parser.add_argument("--nectar_prompts", type=int, default=0, help="extra Nectar questions")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # needed for batched generation with GPT-2

    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    ref_model = None
    if args.kl_coef > 0:
        ref_model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    questions = list(TRAIN_QUESTIONS)
    if args.nectar_prompts:
        questions += load_nectar_questions(args.nectar_prompts)
    env = Environment(questions, min(args.batch_size, len(questions)))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    policy = Policy(model, ref_model, tokenizer, optimizer, device, args)

    os.makedirs(args.out, exist_ok=True)
    history = []
    for epoch in range(args.epochs):
        stats, sample = policy.train_one_epoch(env)
        history.append(stats)
        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            print(
                "epoch: %3d \t loss: %7.3f \t return: %6.3f \t kl: %6.3f \t opening: %.2f"
                " \t closing: %.2f \t correct: %.2f \t ep_len: %.1f"
                % (epoch, stats["loss"], stats["reward"], stats["kl"], stats["opening"],
                   stats["closing"], stats["correct_format"], stats["ep_len"])
            )
            print("   sample:", sample[:200].replace("\n", " "))
        if args.save_every and (epoch + 1) % args.save_every == 0:
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)

    tokenizer.padding_side = "right"
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    with open(os.path.join(args.out, "reward_history.json"), "w") as f:
        json.dump(history, f)
    plot_rewards(history, os.path.join(args.out, "reward_history.png"))
    print(f"Saved RL post-trained model to {args.out}")


if __name__ == "__main__":
    main()
