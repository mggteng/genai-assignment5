# Assignment 5: From Generation to Reasoning

RL post-training of the Module 9 fine-tuned GPT-2 so that every answer follows a fixed format:

> **starts with** "That is a great question"
> **ends with** "let me know if you have any other questions"

## Project structure

```
app/
  main.py        FastAPI app: /generate_with_llm (Module 9), /generate_with_rl (Assignment 5), /check_format
  llm.py         model loading and generation
  rewards.py     shaped format reward used for RL
  common.py      device selection, model paths, prompt format
training/
  sft_train.py   Module 9: fine-tune openai-community/gpt2 on Nectar (question answering)
  rl_train.py    Assignment 5: REINFORCE policy gradient (Module 11 algorithm) on the fine-tuned model
  evaluate.py    compares the format success rate before and after RL
  prompts.py     training and held-out evaluation questions
  push_to_hub.py uploads trained models to the HuggingFace Hub
tests/           reward and API tests (run offline with a tiny random model)
Dockerfile
```

## How the RL works

Same algorithm as the Module 11 notebook (vanilla policy gradient from OpenAI Spinning Up), applied to GPT-2:

| RL concept | Module 11 toy | This assignment |
|---|---|---|
| State | last 3 words | prompt + tokens generated so far |
| Action | next word (1000-word vocab) | next token (GPT-2 vocab, 50257) |
| Policy | `SimpleNet` | fine-tuned GPT-2 |
| Reward | `shaped_reward` (word chain, ends in "m") | `format_reward` (opening, closing, real answer in between) |
| Loss | `-(logp * weights).mean()` | same, `weights = R(tau) - batch mean` |

The reward gives partial credit (for example 0.6 of the opening points for "That is a ..."), so the model gets a learning signal before it produces the whole format. It also penalizes responses with no real content between the two phrases, so the model can't win by writing only the template. A small KL penalty keeps the model close to the Module 9 model.

## Run it

```bash
pip install -r requirements.txt

# 1. Module 9 model: fine-tune GPT-2 on Nectar (about 15 to 30 min on a laptop)
python -m training.sft_train

# 2. RL post-training (about 20 to 40 min on a laptop; use --epochs 100 for a quick run)
python -m training.rl_train

# 3. Before vs after
python -m training.evaluate
```

Training writes `models/gpt2-nectar-rl/reward_history.png` (reward curve) and prints sample outputs every 10 epochs.

## API

```bash
uvicorn app.main:app --reload
```

```bash
curl -X POST localhost:8000/generate_with_rl -H "Content-Type: application/json" \
     -d '{"question": "How do I make a cup of coffee?"}'

curl -X POST localhost:8000/generate_with_llm -H "Content-Type: application/json" \
     -d '{"start_word": "The", "length": 40}'
```

Interactive docs: http://localhost:8000/docs

## Docker

The weights (about 500 MB each) are too big for GitHub, so they are uploaded to the HuggingFace Hub and the image downloads them on startup.

```bash
huggingface-cli login
python -m training.push_to_hub --user YOUR_HF_USERNAME

docker build \
  --build-arg SFT_MODEL_PATH=YOUR_HF_USERNAME/gpt2-nectar-sft \
  --build-arg RL_MODEL_PATH=YOUR_HF_USERNAME/gpt2-nectar-rl \
  -t genai-assignment5 .
docker run -p 8000:80 genai-assignment5
```

Then query http://localhost:8000/generate_with_rl as above. If you build without the build args, the image uses whatever is in `models/`, and falls back to base GPT-2 if that folder is empty.

## Tests

```bash
python -m tests.make_tiny_model /tmp/tiny-gpt2
SFT_MODEL_PATH=/tmp/tiny-gpt2 RL_MODEL_PATH=/tmp/tiny-gpt2 python -m pytest tests
```
