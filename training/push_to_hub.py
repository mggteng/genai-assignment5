"""Upload the trained models to the HuggingFace Hub so the Docker image can load
them on any machine (the weights are too large for GitHub).

    huggingface-cli login            # paste a token with write access
    python -m training.push_to_hub --user YOUR_HF_USERNAME
"""

import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer

from app.common import RL_MODEL_PATH, SFT_MODEL_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True)
    args = parser.parse_args()

    for local, name in [(SFT_MODEL_PATH, "gpt2-nectar-sft"), (RL_MODEL_PATH, "gpt2-nectar-rl")]:
        repo = f"{args.user}/{name}"
        AutoModelForCausalLM.from_pretrained(local).push_to_hub(repo)
        AutoTokenizer.from_pretrained(local).push_to_hub(repo)
        print(f"Uploaded {local} -> https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
