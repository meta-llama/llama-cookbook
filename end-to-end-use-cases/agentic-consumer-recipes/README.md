# Two bounded consumer application recipes

Two small structured-output examples: cinematic story planning with a fixed
character registry and a synthetic activity concierge with deterministic
budget/preference validation. Neither executes external actions, stores
personal data, provides persistent memory nor orchestrates multiple agents.
The examples illustrate a first step toward those larger workflows.

From this directory, no dependencies are required for scripted demonstrations:

    python recipes.py story
    python recipes.py concierge
    python -m unittest test_recipes

For an explicitly configured, OpenAI-compatible Llama inference server:

    python recipes.py story --endpoint http://localhost:8000/v1/chat/completions --model YOUR_LOCAL_MODEL
    python recipes.py concierge --endpoint http://localhost:8000/v1/chat/completions --model YOUR_LOCAL_MODEL

Use a trusted endpoint with a supported Llama checkpoint, following that
server's installation and licensing documentation. Only synthetic prompts
are sent; the example does not configure authentication or expose tools to
the model. A malformed or disallowed output fails validation, rather than
triggering an action. Outputs indicate scripted versus model mode.

Optional future downstream examples:
- [CineVerse OS](https://github.com/suhasagg/CineVerse-Agentic-Entertainment-OS)
- [LifeCanvas OS](https://github.com/suhasagg/LifeCanvas-OS)

Neither project is required, and no live interoperability is claimed.
AI-assisted code. Tests and live Llama inference have not yet been executed.
