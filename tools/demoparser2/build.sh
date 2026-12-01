#!/usr/bin/env bash
# Rebuild the Linux CPython 3.12 wheel with upstream's delayed-broadcast input fix.
set -euo pipefail

out="$(cd -- "$(dirname -- "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
base=44f3a6cc97c62a9efc222fded1b986e034268821
fix=39942c76b96c02ae714406527a058d81bdb30733

git clone --quiet --no-checkout https://github.com/LaihoE/demoparser.git "$work/parser"
cd "$work/parser"
git checkout --quiet --detach "$base"
git diff "$fix^" "$fix" | git apply

# Use the protobuf bindings and game tables checked into this release instead of downloading newer definitions.
rm src/csgoproto/build.rs src/parser/build.rs
cd src/python
sed -i 's/^version = "0.42.1"$/version = "0.42.1+cs2.1"/' Cargo.toml
# Refresh the local package entry in the upstream lockfile before the locked build.
cargo metadata --format-version 1 > /dev/null
# Keep local checkout and Cargo cache paths out of the distributed binary.
export RUSTFLAGS="--remap-path-prefix=$work/parser=/demoparser2 --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
export SOURCE_DATE_EPOCH
SOURCE_DATE_EPOCH="$(git show -s --format=%ct "$fix")"
uvx --from 'maturin[zig]==1.15.0' --with 'ziglang==0.14.1' maturin build --release --locked --strip \
    --zig --target x86_64-unknown-linux-gnu --compatibility manylinux2014 --interpreter python3.12 --out "$out"
