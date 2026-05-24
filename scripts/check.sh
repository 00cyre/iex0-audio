#!/usr/bin/env bash
# Step-by-step requirement check for iex0-audio. Reports OK / WARN / FAIL per
# item and exits non-zero if any FAIL.
set -u

ok=0; warn=0; fail=0
step()  { printf "\n→ %s\n" "$1"; }
pass()  { printf "  \033[32m✓\033[0m %s\n" "$1"; ok=$((ok+1)); }
warns() { printf "  \033[33m⚠\033[0m %s\n" "$1"; warn=$((warn+1)); }
bad()   { printf "  \033[31m✗\033[0m %s\n" "$1"; fail=$((fail+1)); }
hint()  { printf "      \033[2m%s\033[0m\n" "$1"; }

step "macOS Apple Silicon"
if [[ $(uname) == "Darwin" && $(uname -m) == "arm64" ]]; then
  pass "macOS $(sw_vers -productVersion) on $(uname -m)"
else
  warns "non-Apple-Silicon host ($(uname) $(uname -m)) — MPS unavailable, CPU only"
fi

step "Homebrew"
if command -v brew >/dev/null 2>&1; then
  pass "$(brew --version | head -1)"
else
  warns "brew not installed (only needed if 'just' is missing)"
  hint '/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
fi

step "uv (Python package manager)"
if command -v uv >/dev/null 2>&1; then
  pass "$(uv --version)"
else
  bad "uv missing"
  hint "curl -LsSf https://astral.sh/uv/install.sh | sh"
fi

step "just (command runner)"
if command -v just >/dev/null 2>&1; then
  pass "$(just --version)"
else
  warns "just missing (bootstrap.sh will install it via brew)"
  hint "brew install just"
fi

step "Hugging Face CLI auth"
if command -v hf >/dev/null 2>&1; then
  if hf auth whoami 2>/dev/null | grep -qv "Not logged"; then
    pass "logged in as $(hf auth whoami 2>/dev/null | head -1)"
  else
    warns "hf installed but not logged in — gated repos (Stable Audio) will fail"
    hint "hf auth login"
  fi
else
  warns "hf CLI not installed yet (uv sync will install it as a dep)"
  hint "after 'just dev', run: hf auth login"
fi

step "Disk space"
free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
if [[ -z "$free_gb" ]]; then
  warns "could not measure free disk"
elif (( free_gb < 15 )); then
  warns "$free_gb GB free in \$HOME (model caches need ~10–15 GB across presets)"
else
  pass "$free_gb GB free in \$HOME"
fi

printf "\n\033[1mSummary:\033[0m %d ok, %d warn, %d fail\n" "$ok" "$warn" "$fail"
if (( fail > 0 )); then
  printf "\033[31mFix the failures above, then re-run \`just dev\`.\033[0m\n"
  exit 1
fi
printf "Ready. Run \`just dev\` for one-command bootstrap.\n"
