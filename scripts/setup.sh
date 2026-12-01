#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if ! command -v uv >/dev/null; then
    echo "Install uv and make it available on PATH, then rerun scripts/setup.sh." >&2
    exit 1
fi

dotnet=dotnet
if ! (cd tools/annotations && dotnet --version >/dev/null 2>&1); then
    dotnet="$HOME/.dotnet/dotnet"
    if ! (cd tools/annotations && "$dotnet" --version >/dev/null 2>&1); then
        installer="$(mktemp)"
        trap 'unlink -- "$installer"' EXIT
        curl -fsSL https://dot.net/v1/dotnet-install.sh -o "$installer"
        bash "$installer" --jsonfile tools/annotations/global.json --install-dir "$HOME/.dotnet" --no-path
    fi

    mkdir -p "$HOME/.local/bin"
    if [[ ! -e "$HOME/.local/bin/dotnet" && ! -L "$HOME/.local/bin/dotnet" ]]; then
        ln -s "$dotnet" "$HOME/.local/bin/dotnet"
    fi
fi

(
    cd tools/annotations
    "$dotnet" --version
    "$dotnet" build AssetExporter.csproj -c Release -p:RestoreLockedMode=true
)

uv sync --locked --no-dev --extra dataset --extra masks
uv run --no-sync python -c 'from dataset.annotations.assets.tools import setup_tools; setup_tools()'

if ! (cd tools/annotations && dotnet --version >/dev/null 2>&1); then
    echo 'Before running the dataset pipeline, add the SDK to this shell with'
    echo '  export PATH="$HOME/.dotnet:$PATH"'
fi
