"""The two PROFILES tables must agree.

colab/h3_colab_setup.py ships as a single file you paste into a notebook, so it
cannot import from the backend. That duplication is deliberate -- this test is
what keeps it honest. The bug it exists to prevent: the installer downloaded the
unpruned DiT, the int8 encoder and the fp16 VAE while the workflow still named
the pruned DiT, the 4-bit encoder, the int8 VAE and a turbo LoRA, so every
loader in the graph pointed at a file that was never fetched.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.tpl2api import PROFILES as GRAPH_PROFILES  # noqa: E402


def _colab_profiles() -> dict:
    """Read PROFILES out of the colab script without importing it.

    Importing would need torch and the hub client, and would create /content.
    """
    source = (ROOT / "colab" / "h3_colab_setup.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "PROFILES" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("PROFILES not found in colab/h3_colab_setup.py")


def test_same_profile_names() -> None:
    assert set(_colab_profiles()) == set(GRAPH_PROFILES)


def test_filenames_and_steps_agree() -> None:
    colab = _colab_profiles()
    encoders = {
        "nvfp4": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "int8": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "bf16": "qwen3vl_32b_minimax_h3_bf16.safetensors",
    }
    problems = []
    for name, installed in colab.items():
        graph = GRAPH_PROFILES[name]
        # The installer stores repo-relative paths; the graph stores the
        # basename, which is all ComfyUI's dropdowns ever show.
        checks = {
            "dit": Path(installed["dit"]).name,
            "video_vae": Path(installed["video_vae"]).name,
            "encoder": encoders[installed["encoder"]],
            "lora": Path(installed["lora"]).name if installed["lora"] else None,
            "steps": installed["steps"],
        }
        # The draft graph is built from these, and the LoRA it names has to be
        # one the installer actually downloads.
        if installed.get("draft_lora"):
            checks["draft_lora"] = Path(installed["draft_lora"]).name
            checks["draft_steps"] = installed["draft_steps"]
        elif graph.get("draft_lora"):
            problems.append(f"{name}: graph builds a draft but nothing installs its LoRA")
        for field, expected in checks.items():
            if graph.get(field) != expected:
                problems.append(f"{name}.{field}: graph={graph[field]!r} installed={expected!r}")
    assert not problems, "profile drift:\n  " + "\n  ".join(problems)
