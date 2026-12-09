# salt

salt is an OpenAI-compatible server for Hugging Face models on Apple Silicon. Why not have everything in Rust? Did you know salt is a corrosive agent for rust on metals?

## Prerequisites

- A Mac with Apple Silicon (M1 or later)
- Xcode with its command line tools, for the Metal compiler (`xcode-select --install`)
- [Rust](https://rustup.rs) (edition 2024, Rust 1.85 or newer)
- CMake, which MLX is built with (`brew install cmake`)

## Installation

Build and install the `salt` binary:

```bash
cargo install --path .
```

Optionally, install it as `salt.app` in `~/Applications`, so you can start the menu bar
app from Spotlight or Finder:

```bash
salt install
```

## Usage

Start the server with the default model, downloaded from Hugging Face on first use:

```bash
salt
```

Or pick a model (a Hugging Face repo, `owner/name[@revision]`, or a local directory)
and port:

```bash
salt --model mlx-community/Qwen4-35B-A3B-oQ4e-mtp --port 8080
```

Then talk to it like any OpenAI endpoint:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Useful options (see `salt --help` for all):

| Option | Default | Description |
| --- | --- | --- |
| `--model` / `SALT_MODEL` | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | Model to serve |
| `--host` / `SALT_HOST` | `127.0.0.1` | Address to listen on |
| `--port` / `SALT_PORT` | `8080` | Port to listen on |
| `--served-name` | the model | Model name reported to clients |
| `--default-max-tokens` | `8192` | `max_tokens` for requests that give none |
| `--prompt-cache-gb` | `4.0` | Memory for reusing past prompts (0 turns it off) |
| `--no-mtp` | off | Decode without the model's draft head |

Other endpoints: `GET /v1/models`, `GET /health` and `GET /stats`. Gated models read
`HF_TOKEN`, and downloads go to the Hugging Face cache (`HF_HOME`).

To use the menu bar app instead, run `salt ui`, or open salt from Spotlight after
`salt install`. Its log is at `~/Library/Logs/salt.log`.

## Supported Models

- [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)
