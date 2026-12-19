#!/usr/bin/env bash
# Download on the machine where you will run inference. Archives stay compressed.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GQA_DEST="${1:-${GQA_ROOT:-$REPO_ROOT/cache/gqa}}"
mkdir -p "$GQA_DEST"

download() {
    local url="$1" target="$2"
    if [[ -f "$target" ]]; then
        echo "Already present: $target"
        return
    fi
    curl --fail --location --retry 3 --continue-at - "$url" --output "$target.part"
    mv "$target.part" "$target"
}

echo "Downloading official GQA archives to $GQA_DEST (images archive is large)."
download https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip "$GQA_DEST/questions1.2.zip"
download https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip "$GQA_DEST/images.zip"
echo "Ready. No extraction needed. For a custom directory, export GQA_ROOT=$GQA_DEST before running Python."
