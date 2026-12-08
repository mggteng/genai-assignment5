"""Format reward used for RL post-training (Assignment 5).

Target format:
    starts with  "That is a great question"
    ends with    "let me know if you have any other questions"

The reward is *shaped* (like `shaped_reward` in the Module 11 notebook) so the
policy gets partial credit while it is still learning. That gives the policy
gradient a useful signal long before the model produces the full format.
Matching ignores case and punctuation.
"""

import re

OPENING = "That is a great question"
CLOSING = "let me know if you have any other questions"

OPENING_WORDS = OPENING.lower().split()
CLOSING_WORDS = CLOSING.lower().split()

MIN_BODY_WORDS = 5  # the answer must contain real content between the two phrases


def _words(text: str) -> list[str]:
    text = re.sub(r"\bthat['’]s\b", "that is", text.lower())  # "That's" counts as "That is"
    return re.findall(r"[a-z0-9']+", text)


def opening_prefix(text: str) -> float:
    """Fraction of the opening phrase matched, in order, from the very first word."""
    words = _words(text)
    matched = 0
    for target, actual in zip(OPENING_WORDS, words):
        if target != actual:
            break
        matched += 1
    return matched / len(OPENING_WORDS)


def opening_score(text: str) -> float:
    """Exact prefix match, or half credit for opening-phrase words near the start.

    The half credit gives the policy a signal (for example "Great question! ...")
    before it learns the exact opening.
    """
    first = _words(text)[:8]
    near_start = sum(w in first for w in ("great", "question")) / 2
    return max(opening_prefix(text), 0.5 * near_start)


def closing_score(text: str) -> tuple[float, bool]:
    """Longest run of the closing phrase (from its first word) found anywhere.

    Returns (fraction matched, whether the full phrase is the last thing in the text).
    """
    words = _words(text)
    best = 0
    for i in range(len(words)):
        k = 0
        while k < len(CLOSING_WORDS) and i + k < len(words) and words[i + k] == CLOSING_WORDS[k]:
            k += 1
        best = max(best, k)
    at_end = words[-len(CLOSING_WORDS):] == CLOSING_WORDS if words else False
    return best / len(CLOSING_WORDS), at_end


def body_word_count(text: str) -> int:
    """Number of words between the opening and closing phrases."""
    words = _words(text)
    start = round(opening_prefix(text) * len(OPENING_WORDS))  # skip (partial) opening
    # the closing phrase starts at the longest run of its words found in the text
    end, best = len(words), 0
    for i in range(start, len(words)):
        k = 0
        while k < len(CLOSING_WORDS) and i + k < len(words) and words[i + k] == CLOSING_WORDS[k]:
            k += 1
        if k > best:
            end, best = i, k
    return max(0, end - start)


def is_correct_format(text: str) -> bool:
    _, at_end = closing_score(text)
    return opening_prefix(text) == 1.0 and at_end and body_word_count(text) >= MIN_BODY_WORDS


def format_reward(text: str, finished: bool = True) -> tuple[float, dict]:
    """Shaped reward for one generated response.

    +4  * fraction of opening phrase matched at the start
    +4  * fraction of closing phrase matched
    +2  if the full closing phrase is at the very end
    +1  if there is a real answer in between (>= MIN_BODY_WORDS), else -2
    +3  bonus for the exact target format
    -1  if the response was cut off (never produced an end-of-text token)
    """
    o = opening_score(text)
    c, at_end = closing_score(text)
    body = body_word_count(text)

    reward = 4.0 * o + 4.0 * c
    reward += 2.0 if at_end else 0.0
    reward += 1.0 if body >= MIN_BODY_WORDS else -2.0
    correct = opening_prefix(text) == 1.0 and at_end and body >= MIN_BODY_WORDS
    reward += 3.0 if correct else 0.0
    reward -= 0.0 if finished else 1.0

    return reward, {
        "opening_score": o,
        "closing_score": c,
        "closing_at_end": at_end,
        "body_words": body,
        "finished": finished,
        "correct_format": correct,
    }
