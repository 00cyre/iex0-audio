"""Pre-flight check: can the current Hugging Face login reach every preset's repo?

Run automatically by `just dev`. Exits 0 even if some repos are unreachable —
the goal is to surface the issue before the UI launches, not to block startup,
since users may legitimately want to run only a subset of presets.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure the engine package is importable when invoked as `python scripts/check_models.py`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import PRESETS  # noqa: E402


GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
DIM = "\033[2m"
RESET = "\033[0m"


def _status(symbol: str, color: str, text: str) -> None:
    print(f"  {color}{symbol}{RESET} {text}")


def _hint(text: str) -> None:
    print(f"      {DIM}{text}{RESET}")


def main() -> int:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi()
    try:
        whoami = api.whoami()
        user = whoami.get("name") or whoami.get("fullname") or "logged-in user"
    except Exception:
        user = None

    print()
    if user:
        print(f"→ Checking HF model access as {user}")
    else:
        print(f"→ Checking HF model access (not authenticated — gated repos will be inaccessible)")
        _hint("run `hf auth login` and accept gated terms on each model's HF page")

    accessible = 0
    gated_no_access = 0
    other_errors = 0

    for name, preset in PRESETS.items():
        repo = preset.hf_repo
        try:
            api.model_info(repo)
            _status("✓", GREEN, f"{name}  {DIM}({repo}){RESET}")
            accessible += 1
        except GatedRepoError:
            _status("✗", RED, f"{name}  {DIM}({repo}){RESET} — access not granted")
            _hint(f"visit https://huggingface.co/{repo} and click 'Request access'")
            gated_no_access += 1
        except RepositoryNotFoundError:
            _status("✗", RED, f"{name}  {DIM}({repo}){RESET} — repo not found (renamed or removed upstream?)")
            other_errors += 1
        except HfHubHTTPError as e:
            status = getattr(e.response, "status_code", "?")
            _status("⚠", YELLOW, f"{name}  {DIM}({repo}){RESET} — HTTP {status}")
            other_errors += 1
        except Exception as e:
            _status("⚠", YELLOW, f"{name}  {DIM}({repo}){RESET} — {type(e).__name__}: {e}")
            other_errors += 1

    print()
    summary = f"{accessible} accessible"
    if gated_no_access:
        summary += f", {gated_no_access} gated (no access)"
    if other_errors:
        summary += f", {other_errors} other issues"
    print(f"\033[1mModel access summary:\033[0m {summary}")
    if gated_no_access or other_errors:
        _hint("inaccessible presets will fail at generation time; everything else still works")
    print()
    return 0  # never block launch — informational only


if __name__ == "__main__":
    raise SystemExit(main())
