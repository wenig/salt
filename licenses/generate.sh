#!/bin/sh
# Writes THIRD-PARTY-LICENSES: the licenses of every crate salt links (from
# `cargo about`), then those of the native code mlx-sys compiles in and of the
# data tiktoken-rs embeds, kept as text files in licenses/.
#
# Run it after changing dependencies. Needs `cargo install cargo-about --features cli`.
# When mlx-sys moves to a new MLX, refresh licenses/*.txt from the build's _deps.
set -eu
cd "$(dirname "$0")/.."

out=THIRD-PARTY-LICENSES
cargo about generate --locked --fail licenses/about.hbs -o "$out"

native() { # file, title, source
	printf '%s\n' \
		'--------------------------------------------------------------------------------' \
		"$2" \
		'' \
		"Source: $3" \
		''
	cat "licenses/$1"
	printf '\n'
}

{
	printf '\n%s\n%s\n\n' 'Native code and data' '===================='
	native mlx.txt 'MLX v0.32.2 (MIT), compiled in by mlx-sys' \
		'https://github.com/ml-explore/mlx'
	native mlx-c.txt 'mlx-c (MIT), compiled in by mlx-sys' \
		'https://github.com/ml-explore/mlx-c'
	native metal-cpp.txt 'metal-cpp (Apache-2.0), compiled in by MLX' \
		'https://developer.apple.com/metal/cpp/'
	native nlohmann-json.txt 'nlohmann/json v3.11.3 (MIT), compiled in by MLX' \
		'https://github.com/nlohmann/json'
	native fmt.txt '{fmt} 12.1.0 (MIT), compiled in by MLX' \
		'https://github.com/fmtlib/fmt'
	native gguflib.txt 'gguflib (MIT), compiled in by MLX' \
		'https://github.com/antirez/gguf-tools'
	native tiktoken-vocabularies.txt \
		'OpenAI tiktoken vocabularies (MIT), embedded by tiktoken-rs' \
		'https://github.com/openai/tiktoken'
} >>"$out"

echo "wrote $out"
