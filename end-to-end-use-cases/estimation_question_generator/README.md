# Estimation Question Generator with Llama

Generate estimation-game questions with Llama and score guesses with log-ratio scoring, the same method used by the daily estimation game Magnitudle.

## What it does

1. Llama writes one estimation question as JSON: an object, a quantity (weight, height, length, or count), a unit, the true answer, and a short Fermi-style explanation.
2. The player guesses a number.
3. The guess is scored by log-ratio: being off by 2x costs the same whether the guess was too high or too low, so questions of any scale are scored fairly.

This turns question writing, normally a manual bottleneck for estimation games and Fermi-problem practice, into an endless and varied stream, while the explanation teaches the reasoning behind each answer.

## Live demo

A deployed version runs on Cloudflare Workers AI with Llama 3.3 70B Instruct: https://magnitudle-llama.anna-nowak776622.workers.dev/

## Run it

The script talks to any OpenAI-compatible Llama endpoint (for example the Llama API, Together, or a local server). Set two environment variables:

```bash
export LLAMA_API_BASE="https://api.llama.com/compat/v1"   # your provider base URL
export LLAMA_API_KEY="..."                                  # your API key
export LLAMA_MODEL="Llama-3.3-70B-Instruct"                 # model id at your provider
python estimation_game.py
```

## How it works

- A system prompt pins Llama to reply with a single JSON object, so the game can parse the question reliably.
- The parser tolerates providers that return the reply as text or as a JSON object.
- Scoring: `points = round(1000 * exp(-2.2 * log10(max(guess, answer) / min(guess, answer))))`, clamped at 0. A perfect guess scores 1000; 2x off scores about 513; 10x off scores 100.

## Files

- `estimation_game.py`: question generation, parsing, and log-ratio scoring, with a small command-line game loop.
