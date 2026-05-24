#!/usr/bin/env bash
# One-time helper: installs `just` (the command runner) via brew if missing,
# then runs `just dev`. After this, you only need `just dev` for everything.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v just >/dev/null 2>&1; then
  if ! command -v brew >/dev/null 2>&1; then
    echo "✗ brew is required to install just. Install Homebrew first:"
    echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
    exit 1
  fi
  echo "→ installing just (one-time)..."
  brew install just
fi

exec just dev
