"""Compare the Module 9 model and the RL post-trained model on held-out questions.

    python -m training.evaluate
"""

import argparse

from app.common import RL_MODEL_PATH, SFT_MODEL_PATH
from app.llm import LLM
from app.rewards import format_reward
from training.prompts import EVAL_QUESTIONS


def evaluate(path, samples_per_question=3, max_new_tokens=100, temperature=0.7):
    llm = LLM(path)
    correct, rewards, examples = 0, [], []
    for q in EVAL_QUESTIONS:
        for _ in range(samples_per_question):
            ans = llm.answer(q, max_new_tokens=max_new_tokens, temperature=temperature)
            r, info = format_reward(ans)
            rewards.append(r)
            correct += info["correct_format"]
        examples.append((q, ans))
    n = len(EVAL_QUESTIONS) * samples_per_question
    return correct / n, sum(rewards) / n, examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft", default=SFT_MODEL_PATH)
    parser.add_argument("--rl", default=RL_MODEL_PATH)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    for name, path in [("Module 9 model (before RL)", args.sft), ("RL post-trained model", args.rl)]:
        rate, avg_r, examples = evaluate(path, args.samples)
        print(f"\n=== {name}: {path}")
        print(f"Correct format: {rate:.0%}   Average reward: {avg_r:.2f}")
        for q, a in examples[:3]:
            print(f"\nQ: {q}\nA: {a}")


if __name__ == "__main__":
    main()
