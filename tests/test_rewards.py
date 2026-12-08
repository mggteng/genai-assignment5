from app.rewards import format_reward, is_correct_format, opening_prefix, opening_score, closing_score

GOOD = (
    "That is a great question! The sky looks blue because air scatters blue light "
    "more than red light. Let me know if you have any other questions."
)


def test_correct_format_gets_max_reward():
    reward, info = format_reward(GOOD)
    assert info["correct_format"] and is_correct_format(GOOD)
    assert reward == 4 + 4 + 2 + 1 + 3


def test_partial_credit_is_monotonic():
    r_none, _ = format_reward("The sky is blue because of scattering of sunlight in air.")
    r_open, _ = format_reward("That is a great question. The sky is blue because of scattering.")
    r_both, _ = format_reward(GOOD)
    assert r_none < r_open < r_both


def test_opening_must_be_at_start():
    assert opening_prefix("Well, that is a great question") == 0.0
    assert opening_prefix("That is a good question") == 0.6
    assert opening_prefix("That's a great question!") == 1.0
    assert opening_score("Great question! Here is how.") == 0.5


def test_template_without_answer_is_penalized():
    hack = "That is a great question. Let me know if you have any other questions."
    _, info = format_reward(hack)
    assert not info["correct_format"] and info["body_words"] < 5


def test_closing_partial_and_position():
    frac, at_end = closing_score("Hope it helps, let me know if you need anything")
    assert 0 < frac < 1 and not at_end
    frac, at_end = closing_score(GOOD + " Bye now")
    assert frac == 1 and not at_end


def test_truncation_penalty():
    assert format_reward(GOOD, finished=False)[0] == format_reward(GOOD)[0] - 1
