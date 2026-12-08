"""Questions used as RL episode starting states.

Training can also pull extra questions from Nectar (--nectar_prompts N).
EVAL_QUESTIONS are never used for training.
"""

TRAIN_QUESTIONS = [
    "What is the capital of France?",
    "How do I make a cup of coffee?",
    "Why is the sky blue?",
    "What are some tips for staying productive?",
    "How does a car engine work?",
    "What is machine learning?",
    "Can you recommend a good book to read?",
    "How do I improve my sleep?",
    "What is the difference between weather and climate?",
    "How can I save money each month?",
    "What causes earthquakes?",
    "How do I learn to play the guitar?",
    "What is photosynthesis?",
    "How do vaccines work?",
    "What should I pack for a beach vacation?",
    "How do I write a good resume?",
    "What is the tallest mountain in the world?",
    "How do airplanes stay in the air?",
    "What are the benefits of exercise?",
    "How do I cook rice?",
    "What is the stock market?",
    "Why do cats purr?",
    "How can I become a better public speaker?",
    "What is a black hole?",
    "How do I start a vegetable garden?",
    "What is the meaning of life?",
    "How does the internet work?",
    "What are good ways to reduce stress?",
    "How do I change a flat tire?",
    "What is the history of the Olympic Games?",
    "Why do leaves change color in the fall?",
    "How do I prepare for a job interview?",
    "What is renewable energy?",
    "How do bees make honey?",
    "What is the best way to learn a new language?",
    "How can I be more creative?",
    "What is inflation?",
    "How do I bake bread?",
    "What is artificial intelligence?",
    "How do I take care of a houseplant?",
    "What is the speed of light?",
    "How can I make new friends?",
    "Why is water important for the body?",
    "How do I write a short story?",
    "What is a healthy breakfast?",
    "How does recycling help the environment?",
    "What is the difference between a virus and bacteria?",
    "How do I organize my closet?",
    "What are some fun things to do in New York?",
    "How do solar panels work?",
    "What is Python used for?",
    "How do I stop procrastinating?",
    "Why do we dream?",
    "How can I improve my writing?",
    "What is a good gift for a friend?",
    "How do I train my dog to sit?",
    "What is democracy?",
    "How do I make pancakes?",
    "What is the largest ocean?",
    "How can I stay motivated while studying?",
]

EVAL_QUESTIONS = [
    "What is the boiling point of water?",
    "How do I tie a tie?",
    "What are some healthy snacks?",
    "How does a refrigerator work?",
    "What is the moon made of?",
    "How can I learn to code?",
    "Why do birds migrate?",
    "What is a good way to start the day?",
    "How do I make a budget?",
    "What is gravity?",
    "How do I clean my laptop keyboard?",
    "What are the planets in our solar system?",
]


def load_nectar_questions(n: int, skip: int = 20000) -> list[str]:
    """Single-turn Nectar prompts, taken from later in the stream than the SFT data."""
    from datasets import load_dataset

    stream = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)
    out = []
    for i, row in enumerate(stream):
        if i < skip:
            continue
        p = row["prompt"]
        if p.count("Human:") == 1 and len(p) < 400:
            out.append(p)
        if len(out) >= n:
            break
    return out
