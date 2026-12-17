# salt

salt is an OpenAI-compatible server for Hugging Face models on Apple Silicon. Why not have everything in Rust? Did you know salt is a corrosive agent for rust on metals?

## Prerequisites

- A Mac with Apple Silicon
- Xcode command line tools (`xcode-select --install`)
- [Rust](https://rustup.rs) 1.85 or newer
- CMake (`brew install cmake`)

## Installation

```bash
cargo install --path .
```

```bash
salt install
```

## Usage

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "messages": [{"role": "user", "content": "Hello!"}]}'
```

## Supported Models

- [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)

## License

MIT. See [LICENSE](LICENSE). The licenses of the code salt includes are in
[THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES); regenerate it with `licenses/generate.sh`
after changing dependencies.
