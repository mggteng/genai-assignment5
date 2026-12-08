"""API tests. Run after building a tiny model:

    python -m tests.make_tiny_model /tmp/tiny-gpt2
    SFT_MODEL_PATH=/tmp/tiny-gpt2 RL_MODEL_PATH=/tmp/tiny-gpt2 python -m pytest tests/test_api.py
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "/generate_with_rl" in r.json()["endpoints"]


def test_generate_with_llm():
    r = client.post("/generate_with_llm", json={"start_word": "What", "length": 10})
    assert r.status_code == 200
    assert r.json()["generated_text"].startswith("What")


def test_generate_with_rl():
    r = client.post("/generate_with_rl", json={"question": "Why is the sky blue?", "max_new_tokens": 20})
    assert r.status_code == 200
    body = r.json()
    assert "generated_text" in body and "format_check" in body


def test_check_format():
    text = ("That is a great question! Water boils at 100 degrees Celsius at sea level. "
            "Let me know if you have any other questions.")
    r = client.post("/check_format", json={"text": text})
    assert r.json()["format_check"]["correct_format"] is True
