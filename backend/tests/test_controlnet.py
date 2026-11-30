"""Checks on the Fun ControlNet graph surgery.

No ComfyUI and no GPU here, so the tests build a miniature graph of the same
shape as the real one (UNETLoader -> LoRA -> guider/scheduler) and assert that
the patch ends up on the MODEL edge, that every model consumer moves onto it,
and that nothing else is disturbed.

The node and field names under test come from Comfy-Org's published template,
so if a future ComfyUI renames them these tests keep passing while the real
graph breaks. ``validate()`` against a live ``/object_info`` is what catches
that, and ``add_controlnet`` raises before writing anything if the classes are
not installed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import tpl2api  # noqa: E402

# Minimal /object_info: just enough for the classes add_controlnet checks for.
OBJECT_INFO = {
    tpl2api.CONTROLNET["loader"]: {"input": {"required": {"name": [["a.safetensors"]]}}},
    tpl2api.CONTROLNET["apply"]: {
        "input": {
            "required": {"model": ["MODEL"], "model_patch": ["MODEL_PATCH"], "vae": ["VAE"]},
            "optional": {"control_video": ["IMAGE"]},
        }
    },
    "LoadImage": {"input": {"required": {"image": [["example.png"]]}}},
}


def _graph():
    """UNETLoader -> LoraLoaderModelOnly -> {BasicGuider, BasicScheduler}."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "dit.safetensors"}},
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": "turbo.safetensors"},
        },
        "3": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["9", 0]}},
        "4": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "steps": 8}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": "video_vae_fp16.safetensors"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": "audio_vae_fp32.safetensors"}},
        "9": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {"prompt": "x"}},
    }


def test_patch_lands_between_the_model_and_its_consumers() -> None:
    g = _graph()
    tpl2api.add_controlnet(g, OBJECT_INFO)

    apply_id = "control:apply"
    assert g[apply_id]["class_type"] == tpl2api.CONTROLNET["apply"]
    # The apply node reads what the guider used to read...
    assert g[apply_id]["inputs"]["model"] == ["2", 0]
    # ...and both consumers now read the apply node.
    assert g["3"]["inputs"]["model"] == [apply_id, 0]
    assert g["4"]["inputs"]["model"] == [apply_id, 0]


def test_uses_the_video_vae_not_the_audio_one() -> None:
    g = _graph()
    tpl2api.add_controlnet(g, OBJECT_INFO)
    assert g["control:apply"]["inputs"]["vae"] == ["5", 0]


def test_adds_a_loadimage_for_the_control_frames() -> None:
    g = _graph()
    tpl2api.add_controlnet(g, OBJECT_INFO)
    ref = g["control:apply"]["inputs"]["control_video"]
    assert isinstance(ref, list)
    assert g[ref[0]]["class_type"] == "LoadImage"
    assert "image" in g[ref[0]]["inputs"]


def test_defaults_match_the_published_template() -> None:
    g = _graph()
    tpl2api.add_controlnet(g, OBJECT_INFO)
    inp = g["control:apply"]["inputs"]
    assert inp["strength"] == 1.0
    assert inp["start_percent"] == 0.0
    assert inp["end_percent"] == 1.0
    assert inp["model_patch"] == ["control:patch_loader", 0]
    assert g["control:patch_loader"]["inputs"]["name"] == tpl2api.CONTROLNET["patch"]


def test_strength_and_patch_are_overridable() -> None:
    g = _graph()
    tpl2api.add_controlnet(g, OBJECT_INFO, patch="other.safetensors", strength=0.6)
    assert g["control:patch_loader"]["inputs"]["name"] == "other.safetensors"
    assert g["control:apply"]["inputs"]["strength"] == 0.6


def test_does_not_touch_non_model_links() -> None:
    g = _graph()
    before_cond = g["3"]["inputs"]["conditioning"]
    tpl2api.add_controlnet(g, OBJECT_INFO)
    assert g["3"]["inputs"]["conditioning"] == before_cond
    # The LoRA still reads the raw UNET, so the chain is not short-circuited.
    assert g["2"]["inputs"]["model"] == ["1", 0]


def test_refuses_when_the_nodes_are_not_installed() -> None:
    g = _graph()
    with pytest.raises(tpl2api.ConvertError, match="not installed"):
        tpl2api.add_controlnet(g, {"LoadImage": {}})
    # And it must not have half-written the graph.
    assert "control:apply" not in g


def test_refuses_without_a_guider() -> None:
    g = _graph()
    del g["3"]
    with pytest.raises(tpl2api.ConvertError, match="BasicGuider"):
        tpl2api.add_controlnet(g, OBJECT_INFO)


def test_refuses_without_a_video_vae() -> None:
    g = _graph()
    del g["5"]
    with pytest.raises(tpl2api.ConvertError, match="VAELoader"):
        tpl2api.add_controlnet(g, OBJECT_INFO)


def test_mapping_exposes_the_control_image() -> None:
    g = _graph()
    tpl2api.add_controlnet(g, OBJECT_INFO)
    conf = tpl2api.build_mapping(g, OBJECT_INFO)
    control = [i for i in conf["images"] if i.get("from") == "control"]
    assert len(control) == 1, conf["images"]
    assert control[0]["prune_if_missing"] is True
    assert g[control[0]["node"]]["class_type"] == "LoadImage"


def test_control_patch_filename_matches_the_colab_script() -> None:
    """The graph must ask for the file the setup script actually downloads."""
    import ast

    src = (
        Path(__file__).resolve().parents[2] / "colab" / "h3_colab_setup.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(src)
    files = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "CONTROL_FILES" for t in node.targets
        ):
            files = ast.literal_eval(node.value)
    assert files, "CONTROL_FILES not found in the colab script"
    names = [f.split("/")[-1] for f in files]
    assert tpl2api.CONTROLNET["patch"] in names, (tpl2api.CONTROLNET["patch"], names)
    # And it must land in the folder ModelPatchLoader reads.
    assert all(f.startswith("model_patches/") for f in files), files


def test_comfy_knows_how_to_check_the_patch_file() -> None:
    """missing_files() must cover ModelPatchLoader, or a missing patch is silent."""
    from app import comfy

    assert comfy._FILE_INPUTS.get(tpl2api.CONTROLNET["loader"]) == "name"
