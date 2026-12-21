"""Estimation question generator with Llama.

Llama writes one estimation question as JSON (object, quantity, unit,
answer, explanation). The player guesses a number, and the guess is
scored by log-ratio: being off by 2x costs the same whether the guess
was too high or too low, so questions of any scale score fairly.

Works with any OpenAI-compatible Llama endpoint. Configure with:
    LLAMA_API_BASE  e.g. https://api.llama.com/compat/v1
    LLAMA_API_KEY   your provider API key
    LLAMA_MODEL     e.g. Llama-3.3-70B-Instruct
"""

import json
import math
import os
import urllib.request

PROMPT = """You create one estimation question for a daily estimation game.
Pick one interesting real-world object, place, animal, or structure.
Ask how much it weighs, how tall or long it is, or how many of something there are.
Reply with ONLY a JSON object, no other text, in exactly this shape:
{"object":"name of the thing","quantity":"weight or height or length or count","unit":"grams or kilograms or metres or count","answer":123,"explanation":"one or two sentences explaining the true value and how to estimate it"}
The answer must be a realistic number. The explanation must be factual."""


def generate_question() -> dict:
    base = os.environ["LLAMA_API_BASE"].rstrip("/")
    payload = {
        "model": os.environ.get("LLAMA_MODEL", "Llama-3.3-70B-Instruct"),
        "messages": [
            {
                "role": "system",
                "content": "You are a careful question writer for an estimation game. You reply only with valid JSON.",
            },
            {"role": "user", "content": PROMPT},
        ],
        "max_tokens": 300,
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['LLAMA_API_KEY']}",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    text = data["choices"][0]["message"]["content"]
    if not isinstance(text, str):
        text = json.dumps(text)
    question = json.loads(text[text.index("{") : text.rindex("}") + 1])
    question["answer"] = float(question["answer"])
    return question


def score(guess: float, answer: float) -> tuple[float, int]:
    """Log-ratio scoring: 2x off costs the same in either direction."""
    ratio = max(guess, answer) / min(guess, answer)
    points = max(0, round(1000 * math.exp(-2.2 * math.log10(ratio))))
    return ratio, points


def play() -> None:
    question = generate_question()
    print(
        f"Estimate the {question['quantity']} of {question['object']} "
        f"(in {question['unit']})."
    )
    guess = float(input("Your guess: "))
    ratio, points = score(guess, question["answer"])
    print(f"Answer: {question['answer']} {question['unit']}")
    print(f"You were off by {ratio:.2f}x. Score: {points}/1000")
    print(question["explanation"])


if __name__ == "__main__":
    play()
