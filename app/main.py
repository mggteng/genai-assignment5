"""Text Generation API.

Endpoints
    GET  /                    health check, shows which models are loaded
    POST /generate_with_llm   Module 9: fine-tuned GPT-2 (Nectar)
    POST /generate_with_rl    Assignment 5: RL post-trained GPT-2 (formatted answers)
    POST /check_format        score any text with the RL reward function

If you have /generate_text (Module 3) and /generate_with_rnn (Module 7) from earlier
activities, paste them below. Nothing here conflicts with them.
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.common import RL_MODEL_PATH, SFT_MODEL_PATH
from app.llm import get_llm
from app.rewards import CLOSING, OPENING, format_reward

app = FastAPI(title="Text Generation API", version="5.0")


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int = Field(50, ge=1, le=300)


class QuestionRequest(BaseModel):
    question: str = Field(..., examples=["How do I make a cup of coffee?"])
    max_new_tokens: int = Field(120, ge=1, le=300)
    temperature: float = Field(0.7, ge=0.0, le=2.0)


class FormatCheckRequest(BaseModel):
    text: str


@app.get("/")
def root():
    return {
        "message": "Text Generation API",
        "endpoints": ["/generate_with_llm", "/generate_with_rl", "/check_format"],
        "sft_model": SFT_MODEL_PATH,
        "rl_model": RL_MODEL_PATH,
        "target_format": {"starts_with": OPENING, "ends_with": CLOSING},
    }


@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest):
    llm = get_llm(SFT_MODEL_PATH)
    generated_text = llm.continue_text(request.start_word, request.length)
    return {"generated_text": generated_text, "model": llm.source}


@app.post("/generate_with_rl")
def generate_with_rl(request: QuestionRequest):
    llm = get_llm(RL_MODEL_PATH)
    answer = llm.answer(request.question, request.max_new_tokens, request.temperature)
    reward, info = format_reward(answer)
    return {
        "question": request.question,
        "generated_text": answer,
        "model": llm.source,
        "format_reward": reward,
        "format_check": info,
    }


@app.post("/check_format")
def check_format(request: FormatCheckRequest):
    reward, info = format_reward(request.text)
    return {"format_reward": reward, "format_check": info}
