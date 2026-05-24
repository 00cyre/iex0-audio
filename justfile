HERE := justfile_directory()

# Launch the dashboard (auto-bootstraps on first run)
default: dev

# Launch the dashboard. First run installs deps via uv sync, then opens the browser.
dev:
    #!/usr/bin/env bash
    set -e
    bash scripts/check.sh >&2
    if [ ! -d "{{HERE}}/.venv" ] || [ ! -f "{{HERE}}/.venv/bin/python" ] || ! "{{HERE}}/.venv/bin/python" -c "import gradio" 2>/dev/null; then
        echo "→ installing python deps (uv sync) — slow on first run"
        cd "{{HERE}}" && uv sync
    fi
    cd "{{HERE}}" && uv run python scripts/check_models.py
    echo "→ launching dashboard at http://127.0.0.1:7860"
    cd "{{HERE}}" && uv run python webui.py

# Pull in Stable Audio 3 (optional engine, ships from GitHub not PyPI).
# Upstream pins CUDA torch, so we install with --no-deps into the existing venv.
sync-sa3:
    #!/usr/bin/env bash
    set -e
    cd "{{HERE}}"
    if [ ! -d ".venv" ]; then
        echo "→ no .venv yet; run \`just dev\` once first"; exit 1
    fi
    echo "→ installing stable_audio_3 from GitHub with --no-deps (CUDA torch pin is skipped)"
    uv pip install --no-deps "git+https://github.com/Stability-AI/stable-audio-3.git"
    echo "→ verifying:"
    uv run python -c "from stable_audio_3 import StableAudioModel; print('  ✓ stable_audio_3 import works')"

# Just run the requirement check.
check:
    bash scripts/check.sh

# Remove the local venv (destructive — prompts).
clean:
    #!/usr/bin/env bash
    read -p "Delete {{HERE}}/.venv? [y/N] " ans
    if [ "$ans" = "y" ] || [ "$ans" = "Y" ]; then
        rm -rf "{{HERE}}/.venv" && echo "  ✓ removed"
    else
        echo "  cancelled"
    fi
