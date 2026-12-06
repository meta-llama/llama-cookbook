# Serve Llama 3.2 locally on Apple Silicon with Rapid-MLX

Run Llama 3.2 3B Instruct on an Apple Silicon Mac and send a text prompt to
Rapid-MLX's local OpenAI-compatible API.

## Prerequisites

- An Apple Silicon Mac and `uv`, `curl`, and `jq` on your `PATH`.
- Space for the Python environment and the model download. The checkpoint
  download was approximately 1.8 GB.

This recipe uses the [MLX Community 4-bit conversion of Llama 3.2 3B Instruct](https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit)
under the Llama 3.2 Community License. The pinned checkpoint is publicly
downloadable.

## Install the runtime and download the model

In the first terminal, create a dedicated Python environment outside the
cookbook checkout:

```bash
runtime_dir="$HOME/llama-rapid-mlx"
mkdir -p "$runtime_dir"
uv venv --python 3.12 "$runtime_dir/.venv"
uv pip install --python "$runtime_dir/.venv/bin/python" 'rapid-mlx==1.1.5'
export DO_NOT_TRACK=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$runtime_dir/hf-home"
```

Download the pinned revision and capture its local snapshot path:

```bash
model_dir=$("$runtime_dir/.venv/bin/python" - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    repo_id="mlx-community/Llama-3.2-3B-Instruct-4bit",
    revision="7f0dc925e0d0afb0322d96f9255cfddf2ba5636e",
))
PY
)
```

## Start the local server

Pass the snapshot path so Rapid-MLX serves the pinned files. Bind to
`127.0.0.1` to keep the server reachable only from this Mac.

```bash
"$runtime_dir/.venv/bin/rapid-mlx" serve "$model_dir" \
  --host 127.0.0.1 --port 8000
```

## Discover the model and send a prompt

Leave the server running. In a second terminal, get the model ID from
`/v1/models`. When serving a local snapshot, Rapid-MLX returns its path as
the ID.

```bash
base_url=http://127.0.0.1:8000/v1
model_id=$(curl --fail --silent --show-error "$base_url/models" \
  | jq -er '.data[0].id')
printf '%s\n' "$model_id"
```

Use the returned ID in a chat completion request:

```bash
jq -n --arg model "$model_id" '{
  model: $model,
  messages: [{
    role: "user",
    content: "What is the capital of France? Answer in one sentence."
  }],
  temperature: 0,
  max_tokens: 32
}' | curl --fail-with-body --silent --show-error \
  "$base_url/chat/completions" \
  -H 'Content-Type: application/json' \
  --data-binary @-
```

The smoke test ran on an Apple M5 with 16 GB of unified memory, using
Rapid-MLX 1.1.5 and the pinned model revision above. The full generated
message was `The capital of France is Paris.` and the API returned
`finish_reason: "stop"`.

Press **Ctrl+C** in the first terminal to stop the server.
