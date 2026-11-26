"""Turn an official ComfyUI MiniMax-H3 template into an API workflow + mapping.

``comfy.py`` needs a flat **API-format** graph. The templates Comfy-Org ships are
UI-format and wrap the whole H3 pipeline in a *subgraph*, which the ComfyUI web
frontend flattens for you when you click "Save (API Format)". This module does
that flattening headlessly, so you never have to open the browser:

    python -m app.tpl2api t2v i2v

It needs a reachable ComfyUI (``COMFY_URL``) because only the server knows the
authoritative input order of each node class -- that is what maps a UI node's
positional ``widgets_values`` back onto input *names*. Guessing that order is how
hand-written converters produce graphs that queue but render nonsense, so this
one asks, and fails loudly when anything does not line up.

What it writes into ``H3_WORKFLOW_DIR``:
  * ``<mode>.json``    -- the flat API graph, subgraphs expanded, dead nodes pruned
  * ``mapping.json``   -- which node fields the UI's params patch (merged, not clobbered)
  * ``templates/*.json`` -- the downloaded template, cached for offline re-runs
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import config

# Mode -> template in Comfy-Org/workflow_templates.
TEMPLATES = {
    "t2v": "video_minimax_h3_t2v",
    "i2v": "video_minimax_h3_i2v",
    "r2v": "video_minimax_h3_r2v",
    "multiframe": "video_minimax_h3_multiframe_reference",
}
TEMPLATE_URL = (
    "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/{name}.json"
)

# Types the ComfyUI frontend renders as a widget rather than an input socket.
# Anything else (IMAGE, MODEL, CLIP, VAE, LATENT, VIDEO, ...) is link-only.
# COMFY_DYNAMICCOMBO_V3 is a combo whose chosen key can reveal further inputs
# (SaveVideo's format/codec); its value is just that key.
DYNAMIC_COMBO = "COMFY_DYNAMICCOMBO_V3"
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", DYNAMIC_COMBO}

# Node classes that take the UI's params, and which of their inputs we patch.
# Keyed by class so this keeps working if Comfy renumbers the templates.
PATCH_TARGETS = {
    "MiniMaxH3ImageToVideo": {
        "prompt": "$prompt",
        "width": "$width",
        "height": "$height",
        "length": "$num_frames",
    },
    "MiniMaxH3ReferenceToVideo": {
        "prompt": "$prompt",
        "width": "$width",
        "height": "$height",
        "length": "$num_frames",
    },
    "RandomNoise": {"noise_seed": "$seed"},
    "BasicScheduler": {"steps": "$steps"},
}
# Where the first/last frame images go, by the H3 node's own input name.
IMAGE_INPUTS = {"first_frame": "first", "last_frame": "last"}


# Values forced onto a subgraph's promoted inputs, matched on their label (the name
# the template shows) or their raw name. The templates ship with turbo off, which
# routes around the 8-step LoRA and leaves the sampler on the slow 20-step path;
# the turbo LoRA is the whole reason this build fits in a couple of minutes.
TURBO_OVERRIDES = {"turbo_mode": True}

# The weights each profile installs, by the basename ComfyUI sees in its models
# folders. This mirrors PROFILES in colab/h3_colab_setup.py, which cannot import
# from here -- it ships as one file you paste into a notebook. check_profiles()
# in tests compares the two so they cannot drift apart silently.
#
# Without this the graph and the installed weights disagree: the template bakes
# in whatever Comfy-Org shipped it with, and ComfyUI answers /prompt with
# value_not_in_list for every loader whose file was never downloaded.
PROFILES = {
    "fast": {
        "dit": "minimax_h3_fl2va_pruned_w6a8.safetensors",
        "encoder": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
        "lora": "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "steps": 4,
    },
    "balanced": {
        "dit": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "encoder": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
        "lora": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "steps": 8,
    },
    "quality": {
        "dit": "minimax_h3_fl2va_int8_convrot.safetensors",
        "encoder": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "video_vae": "minimax_h3_video_vae_fp16.safetensors",
        "lora": None,
        # A second graph, same weights: the turbo LoRA patches this exact DiT,
        # so <mode>.draft.json and <mode>.json share the encoder, the DiT and
        # the VAE. Explore seeds and prompts on the draft, then re-render the
        # keeper at full steps on the same seed with nothing to reload.
        "draft_lora": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "draft_steps": 8,
        # 30, not 50. Comfy's own H3 docs default to 20 and suggest ~25 when
        # motion matters; the only report of gains past that puts them in fine
        # repeating detail up to ~50. 30 takes the documented range plus margin
        # instead of paying 2.5x the sampling time for an unmeasured 50.
        "steps": 30,
    },
}
DEFAULT_PROFILE = "quality"


# Nodes whose output is a constant we can compute here, so the graph that reaches
# ComfyUI has plain numbers where the editor had helper wiring.
PRIMITIVES = {"PrimitiveInt", "PrimitiveFloat", "PrimitiveString", "PrimitiveBoolean"}


class ConvertError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def _get_json(url: str, timeout: int = 60) -> Any:
    req = urllib.request.Request(url)
    if config.COMFY_TOKEN and url.startswith(config.COMFY_URL):
        req.add_header("Authorization", f"Bearer {config.COMFY_TOKEN}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ConvertError(f"GET {url} -> {exc.code} {exc.reason}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise ConvertError(f"GET {url} failed: {exc}") from exc


def fetch_object_info() -> Dict[str, Any]:
    info = _get_json(f"{config.COMFY_URL}/object_info")
    if not isinstance(info, dict) or "SaveVideo" not in info:
        raise ConvertError(
            f"{config.COMFY_URL}/object_info does not look like ComfyUI. "
            "Is COMFY_URL (and COMFY_TOKEN) pointing at the Colab tunnel?"
        )
    return info


def load_template(mode: str, refresh: bool = False) -> Dict[str, Any]:
    """Return the UI-format template for ``mode``, downloading it once."""
    if mode not in TEMPLATES:
        raise ConvertError(f"unknown mode '{mode}'. Known: {', '.join(TEMPLATES)}")
    name = TEMPLATES[mode]
    cache_dir = config.WORKFLOW_DIR / "templates"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{name}.json"
    if cached.is_file() and not refresh:
        return json.loads(cached.read_text(encoding="utf-8"))
    data = _get_json(TEMPLATE_URL.format(name=name))
    cached.write_text(json.dumps(data), encoding="utf-8")
    return data


# --------------------------------------------------------------------------- #
# object_info -> widget order
# --------------------------------------------------------------------------- #
def _spec_is_combo(spec: Any) -> bool:
    return isinstance(spec, list) and bool(spec) and isinstance(spec[0], list)


def _spec_is_dynamic_combo(spec: Any) -> bool:
    return isinstance(spec, list) and bool(spec) and spec[0] == DYNAMIC_COMBO


def _spec_is_widget(spec: Any) -> bool:
    if _spec_is_combo(spec):
        return True  # a COMBO: the type *is* the list of choices
    type_name = spec[0] if isinstance(spec, list) and spec else spec
    return isinstance(type_name, str) and type_name in WIDGET_TYPES


def _spec_options(spec: Any) -> Dict[str, Any]:
    if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1]
    return {}


def _spec_default(spec: Any) -> Any:
    """The value ComfyUI would use when a widget was never set."""
    options = _spec_options(spec)
    if "default" in options:
        return options["default"]
    if _spec_is_dynamic_combo(spec):
        keys = [o.get("key") for o in options.get("options") or [] if isinstance(o, dict)]
        return keys[0] if keys else None
    if _spec_is_combo(spec):
        return spec[0][0] if spec[0] else None
    return {"INT": 0, "FLOAT": 0.0, "BOOLEAN": False, "STRING": ""}.get(
        spec[0] if isinstance(spec, list) and spec else spec
    )


def _value_fits(spec: Any, value: Any) -> bool:
    """Cheap sanity check that a positional widget value landed on the right input.

    Widget values are matched by position, so a node class that gained or lost a
    widget would silently shift every later value -- a prompt into a width field,
    say. Comparing the value's type against the declared one catches that; a
    trailing widget the template simply predates does not trip it.
    """
    if _spec_is_combo(spec):
        return True  # choices vary with what is installed; nothing to check
    type_name = spec[0] if isinstance(spec, list) and spec else spec
    if type_name == DYNAMIC_COMBO:
        return isinstance(value, str)
    if type_name == "INT":
        return isinstance(value, int) and not isinstance(value, bool) or (
            isinstance(value, float) and value.is_integer()
        )
    if type_name == "FLOAT":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "BOOLEAN":
        return isinstance(value, bool)
    if type_name == "STRING":
        return isinstance(value, str)
    return True


def widget_names(class_type: str, object_info: Dict[str, Any]) -> List[Optional[str]]:
    """Input names in ``widgets_values`` order, ``None`` for pseudo-widgets.

    ComfyUI's frontend appends a hidden "control_after_generate" widget right
    after any input that asks for one (seeds, mostly), which shifts every later
    value by one slot. Those slots come back as ``None`` so callers skip them.
    """
    node_def = object_info.get(class_type)
    if node_def is None:
        raise ConvertError(
            f"node class '{class_type}' is not installed on this ComfyUI. "
            "Install the pinned ComfyUI tag (v0.46.1 or newer) and retry."
        )
    inputs = node_def.get("input", {}) or {}
    order = node_def.get("input_order") or {}
    names: List[Optional[str]] = []
    for section in ("required", "optional"):
        section_inputs = inputs.get(section) or {}
        keys = order.get(section) or list(section_inputs.keys())
        for key in keys:
            spec = section_inputs.get(key)
            if spec is None or not _spec_is_widget(spec):
                continue
            names.append(key)
            if _spec_options(spec).get("control_after_generate"):
                names.append(None)
    return names


def _declared_inputs(class_type: str, object_info: Dict[str, Any]) -> Dict[str, Any]:
    inputs = (object_info.get(class_type, {}).get("input") or {})
    return {**(inputs.get("required") or {}), **(inputs.get("optional") or {})}


def _required_inputs(class_type: str, object_info: Dict[str, Any]) -> List[str]:
    return list((object_info.get(class_type, {}).get("input") or {}).get("required") or {})


# --------------------------------------------------------------------------- #
# Flattening
#
# A value is either a literal or a link, written the way the API format wants it:
# ``["<node id>", <output slot>]``.
# --------------------------------------------------------------------------- #
Link = List[Any]


def _normalize_links(links: Any) -> Dict[int, Tuple[Any, int]]:
    """link id -> (origin node id, origin output slot), for both link encodings.

    Top-level graphs store links as arrays, subgraph definitions as objects.
    """
    out: Dict[int, Tuple[Any, int]] = {}
    for link in links or []:
        if isinstance(link, dict):
            out[link["id"]] = (link["origin_id"], link["origin_slot"])
        elif isinstance(link, list) and len(link) >= 5:
            out[link[0]] = (link[1], link[2])
    return out


def _subgraph_output_source(sub: Dict[str, Any], slot: int) -> Tuple[Any, int]:
    """Which inner node feeds the subgraph's output ``slot`` (via virtual node -20)."""
    for link in sub.get("links") or []:
        if isinstance(link, dict) and link.get("target_id") == -20 and link.get("target_slot") == slot:
            return link["origin_id"], link["origin_slot"]
    raise ConvertError(f"subgraph '{sub.get('name')}' output slot {slot} is not connected")


class _Flattener:
    def __init__(
        self,
        template: Dict[str, Any],
        object_info: Dict[str, Any],
        overrides: Optional[Dict[str, Any]] = None,
    ):
        self.object_info = object_info
        self.overrides = overrides or {}
        self.subgraphs = {
            s["id"]: s for s in (template.get("definitions") or {}).get("subgraphs") or []
        }
        self.out: Dict[str, Dict[str, Any]] = {}
        # Literal widget values per emitted node, kept so we can put a link-fed
        # input back to a plain number when the UI needs to patch it.
        self.widget_defaults: Dict[str, Dict[str, Any]] = {}
        # subgraph instance id -> {output slot: (real node id, slot)}. Applied in
        # one pass at the end, because a node consuming a subgraph output may be
        # emitted either before or after the instance itself.
        self.aliases: Dict[str, Dict[int, Tuple[str, int]]] = {}

    # -- entry point ------------------------------------------------------- #
    def run(self, template: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        self._walk(
            nodes=template.get("nodes") or [],
            links=_normalize_links(template.get("links")),
            prefix="",
            boundary={},
        )
        self._apply_aliases()
        return self.out

    def _apply_aliases(self) -> None:
        for nid, node in self.out.items():
            for name, value in list(node["inputs"].items()):
                seen = 0
                while isinstance(value, list) and len(value) == 2 and value[0] in self.aliases:
                    target = self.aliases[value[0]].get(value[1])
                    if target is None:
                        raise ConvertError(f"{nid}.{name}: dangling subgraph output {value}")
                    value = [target[0], target[1]]
                    seen += 1
                    if seen > 32:  # nested subgraphs, not a cycle
                        raise ConvertError(f"{nid}.{name}: subgraph aliases do not terminate")
                node["inputs"][name] = value

    # -- helpers ----------------------------------------------------------- #
    def _nid(self, prefix: str, node_id: Any) -> str:
        return f"{prefix}{node_id}"

    def _node_widgets(self, node: Dict[str, Any], class_type: str) -> Dict[str, Any]:
        """Positional ``widgets_values`` -> ``{input name: literal}``."""
        values = node.get("widgets_values")
        if not isinstance(values, list) or not values:
            return {}
        names = widget_names(class_type, self.object_info)
        declared = _declared_inputs(class_type, self.object_info)
        out: Dict[str, Any] = {}
        for index, name in enumerate(names):
            if name is None:  # control_after_generate and friends
                continue
            spec = declared.get(name)
            if index >= len(values):
                # This ComfyUI has widgets the template predates. They sit at the
                # end and ComfyUI's own defaults are the right answer for them.
                out[name] = _spec_default(spec)
                continue
            if not _value_fits(spec, values[index]):
                raise ConvertError(
                    f"{class_type}.{name} expects {spec[0] if isinstance(spec, list) else spec} "
                    f"but the template's widget {index} holds {values[index]!r}. The node's "
                    f"inputs {names} no longer line up with the template -- re-pull it with "
                    "--refresh, or pin ComfyUI to the tag the template was built for."
                )
            out[name] = values[index]
        return out

    def _resolve(
        self,
        link_id: Any,
        links: Dict[int, Tuple[Any, int]],
        prefix: str,
        boundary: Dict[str, Any],
        sub: Optional[Dict[str, Any]],
    ) -> Any:
        """Turn a link id into a literal or an API-format ``[id, slot]`` pair."""
        if link_id is None or link_id not in links:
            return None
        origin_id, origin_slot = links[link_id]
        if origin_id == -10:  # the subgraph's virtual input node
            if sub is None:
                raise ConvertError("found a subgraph boundary link outside a subgraph")
            name = (sub.get("inputs") or [])[origin_slot]["name"]
            return boundary.get(name)
        return [self._nid(prefix, origin_id), origin_slot]

    # -- the walk ---------------------------------------------------------- #
    def _walk(
        self,
        nodes: List[Dict[str, Any]],
        links: Dict[int, Tuple[Any, int]],
        prefix: str,
        boundary: Dict[str, Any],
        sub: Optional[Dict[str, Any]] = None,
    ) -> None:
        for node in nodes:
            class_type = node.get("type")
            if class_type in (None, "MarkdownNote", "Note", "Reroute"):
                continue
            if class_type in self.subgraphs:
                self._expand_subgraph(node, links, prefix, boundary, sub)
                continue
            try:
                self._emit(node, class_type, links, prefix, boundary, sub)
            except ConvertError as exc:
                # Templates ship editor-only helpers (resolution pickers, size
                # readouts) that this ComfyUI may not have. Record the problem and
                # let pruning decide: it only matters if the node survives.
                nid = self._nid(prefix, node["id"])
                self.out[nid] = {
                    "class_type": class_type,
                    "inputs": {},
                    "_meta": {"title": node.get("title") or class_type},
                    "_error": str(exc),
                }
                self.widget_defaults[nid] = {}

    def _emit(
        self,
        node: Dict[str, Any],
        class_type: str,
        links: Dict[int, Tuple[Any, int]],
        prefix: str,
        boundary: Dict[str, Any],
        sub: Optional[Dict[str, Any]],
    ) -> None:
        nid = self._nid(prefix, node["id"])
        declared = _declared_inputs(class_type, self.object_info)
        widgets = self._node_widgets(node, class_type)
        # Widget literals first; a link on the same input wins over its literal.
        inputs: Dict[str, Any] = {k: v for k, v in widgets.items() if k in declared}
        for slot in node.get("inputs") or []:
            name = slot.get("name")
            # Dynamic multi-inputs are declared once as a group ("values") and
            # serialized per socket ("values.a"), which is also how the API format
            # carries them -- so keep the dotted name.
            if name not in declared and str(name).split(".")[0] not in declared:
                continue
            value = self._resolve(slot.get("link"), links, prefix, boundary, sub)
            # value is None for an unconnected socket: keep whatever literal the
            # widget held, and otherwise leave the input out of the graph.
            if value is not None:
                inputs[name] = value
        self.out[nid] = {
            "class_type": class_type,
            "inputs": inputs,
            "_meta": {"title": node.get("title") or class_type},
        }
        self.widget_defaults[nid] = widgets

    def _expand_subgraph(
        self,
        node: Dict[str, Any],
        links: Dict[int, Tuple[Any, int]],
        prefix: str,
        boundary: Dict[str, Any],
        sub: Optional[Dict[str, Any]],
    ) -> None:
        inner = self.subgraphs[node["type"]]
        declared_inputs = inner.get("inputs") or []

        # widgets_values on the instance line up with the subgraph's widget-typed
        # inputs, in the order the definition declares them.
        widget_slots = [i for i in declared_inputs if i.get("type") in WIDGET_TYPES]
        values = node.get("widgets_values") or []
        if len(values) < len(widget_slots):
            raise ConvertError(
                f"subgraph '{inner.get('name')}': {len(values)} widget values for "
                f"{len(widget_slots)} promoted inputs"
            )
        new_boundary: Dict[str, Any] = {
            slot["name"]: values[i] for i, slot in enumerate(widget_slots)
        }
        # A real link into the instance overrides the stored widget value.
        for idx, slot in enumerate(node.get("inputs") or []):
            resolved = self._resolve(slot.get("link"), links, prefix, boundary, sub)
            if resolved is not None:
                new_boundary[slot["name"]] = resolved
            elif slot.get("name") not in new_boundary:
                new_boundary[slot["name"]] = None

        # Forced values (turbo on, ...) win over both the widget and any link.
        for slot in declared_inputs:
            key = slot.get("label") or slot.get("name")
            if key in self.overrides:
                new_boundary[slot["name"]] = self.overrides[key]

        inner_prefix = f"{self._nid(prefix, node['id'])}:"
        self._walk(
            nodes=inner.get("nodes") or [],
            links=_normalize_links(inner.get("links")),
            prefix=inner_prefix,
            boundary=new_boundary,
            sub=inner,
        )
        # Note which inner node really produces each of the instance's outputs.
        remap: Dict[int, Tuple[str, int]] = {}
        for slot_index in range(len(inner.get("outputs") or [])):
            origin_id, origin_slot = _subgraph_output_source(inner, slot_index)
            remap[slot_index] = (f"{inner_prefix}{origin_id}", origin_slot)
        self.aliases[self._nid(prefix, node["id"])] = remap


# --------------------------------------------------------------------------- #
# Post-processing
# --------------------------------------------------------------------------- #
def _find_by_class(graph: Dict[str, Any], class_type: str) -> List[str]:
    return [nid for nid, n in graph.items() if n["class_type"] == class_type]


def literalize(graph: Dict[str, Any], defaults: Dict[str, Dict[str, Any]]) -> List[str]:
    """Detach the inputs the UI patches, so they hold a plain value again.

    In the templates ``length`` comes out of a math node, ``width``/``height`` out
    of a Resolution Selector and ``steps`` out of a turbo switch. Those are handy
    in the editor and useless over the API -- the backend cannot write a number
    into an input that is fed by a link. Cutting them loose (and keeping the value
    the template shipped) leaves one obvious place to patch, and the now-orphaned
    helper nodes get pruned right after.
    """
    notes: List[str] = []
    for class_type, fields in PATCH_TARGETS.items():
        for nid in _find_by_class(graph, class_type):
            for field in fields:
                current = graph[nid]["inputs"].get(field)
                if not isinstance(current, list):
                    continue
                fallback = defaults.get(nid, {}).get(field)
                if fallback is None:
                    raise ConvertError(
                        f"{class_type}.{field} is link-fed and the template kept no "
                        "literal for it, so there is nothing to fall back to."
                    )
                graph[nid]["inputs"][field] = fallback
                notes.append(f"{class_type}.{field}: detached link, default {fallback!r}")
    return notes


_MATH_FUNCS = {
    "max": max, "min": min, "round": round, "int": int, "float": float, "abs": abs,
    "ceil": math.ceil, "floor": math.floor, "sqrt": math.sqrt, "pow": pow,
}
_MATH_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def eval_expression(expression: str, variables: Dict[str, Any]) -> Any:
    """Evaluate a Math Expression node's formula, arithmetic only.

    Used to turn ``max(5, round(a * 24)) + ...`` -- the template's seconds-to-frames
    snap -- into the number it produces, so ``length`` arrives as a plain int.
    Anything outside the whitelist raises and the caller keeps the link instead.
    """

    def walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ConvertError(f"expression uses unknown name '{node.id}'")
            return variables[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = walk(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in _MATH_BINOPS:
            return _MATH_BINOPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func = _MATH_FUNCS.get(node.func.id)
            if func is None or node.keywords:
                raise ConvertError(f"expression calls unsupported '{getattr(node.func, 'id', '?')}'")
            return func(*[walk(a) for a in node.args])
        raise ConvertError(f"expression has unsupported syntax: {ast.dump(node)[:80]}")

    return walk(ast.parse(expression.strip(), mode="eval"))


def fold_constants(graph: Dict[str, Any]) -> List[str]:
    """Replace helper nodes whose output is already decided by their value.

    Primitives, the turbo on/off switches and the seconds-to-frames expression are
    editor conveniences. Resolving them here is what lets the backend patch
    ``steps`` and ``length`` directly, and it keeps the turbo LoRA on the model
    path instead of leaving a switch to decide at run time.
    """
    notes: List[str] = []
    for _ in range(len(graph) + 1):  # a fold can expose the next one
        folded: Dict[str, Any] = {}
        for nid, node in graph.items():
            class_type, inputs = node["class_type"], node["inputs"]
            if class_type in PRIMITIVES and not isinstance(inputs.get("value"), list):
                folded[nid] = inputs.get("value")
            elif class_type == "ComfySwitchNode" and isinstance(inputs.get("switch"), bool):
                folded[nid] = inputs.get("on_true" if inputs["switch"] else "on_false")
            elif class_type == "ComfyMathExpression":
                variables = {
                    key.split(".")[-1]: value
                    for key, value in inputs.items()
                    if key.startswith("values.") and not isinstance(value, list)
                }
                try:
                    folded[nid] = eval_expression(str(inputs.get("expression", "")), variables)
                except (ConvertError, SyntaxError, ValueError, ZeroDivisionError, TypeError):
                    continue
        folded = {k: v for k, v in folded.items() if v is not None}
        if not folded:
            break
        for node in graph.values():
            for name, value in list(node["inputs"].items()):
                if isinstance(value, list) and len(value) == 2 and value[0] in folded:
                    node["inputs"][name] = folded[value[0]]
        for nid in folded:
            notes.append(f"{graph[nid]['class_type']} -> {folded[nid]!r}")
            del graph[nid]
    return notes


def add_last_frame_loader(graph: Dict[str, Any], object_info: Dict[str, Any]) -> bool:
    """Give the H3 node a second image loader for the last frame.

    The i2v template wires only ``first_frame``, but the checkpoint is an fl2va
    (first-*and-last*-frame) build and the UI offers both. The loader is marked
    ``prune_if_missing`` in the mapping, so a job that sends no last frame drops
    it again instead of queuing a LoadImage pointing at nothing.
    """
    if "LoadImage" not in object_info:
        return False
    for nid in _find_by_class(graph, "MiniMaxH3ImageToVideo"):
        node = graph[nid]
        if "last_frame" in node["inputs"]:
            continue
        if "last_frame" not in _declared_inputs("MiniMaxH3ImageToVideo", object_info):
            continue
        existing = node["inputs"].get("first_frame")
        default = "example.png"
        if isinstance(existing, list) and existing[0] in graph:
            default = graph[existing[0]]["inputs"].get("image", default)
        loader_id = f"{nid}:last_frame_loader"
        graph[loader_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": default},
            "_meta": {"title": "Load Last Frame (added by tpl2api)"},
        }
        node["inputs"]["last_frame"] = [loader_id, 0]
        return True
    return False


def _bypass(graph: Dict[str, Any], nid: str, passthrough: str) -> None:
    """Delete a node, reconnecting anything that read its output slot 0.

    ``passthrough`` names the input carrying the value the node forwarded, so
    consumers end up wired to whatever fed it.
    """
    upstream = graph[nid]["inputs"].get(passthrough)
    del graph[nid]
    for node in graph.values():
        for field, value in list(node.get("inputs", {}).items()):
            if isinstance(value, list) and len(value) == 2 and value[0] == nid:
                if upstream is None:
                    del node["inputs"][field]
                else:
                    node["inputs"][field] = upstream


def apply_profile(graph: Dict[str, Any], conf: Dict[str, Any]) -> List[str]:
    """Point every loader at the weights this profile actually installs.

    The template arrives wired to whatever Comfy-Org shipped it with -- for the
    H3 templates that is the pruned DiT, the 4-bit text encoder, the int8 VAE
    and a turbo LoRA. Leave those in and a 'quality' install answers /prompt
    with value_not_in_list four times over, because none of those files were
    downloaded. The steps and the LoRA have to move together too: an 8-step
    LoRA sampled at 4 steps looks half-finished, and the unpruned model at 4
    steps is worse than the pruned one at 8.
    """
    notes: List[str] = []

    for nid in _find_by_class(graph, "UNETLoader"):
        graph[nid]["inputs"]["unet_name"] = conf["dit"]
        notes.append(f"unet_name -> {conf['dit']}")
    for nid in _find_by_class(graph, "CLIPLoader"):
        graph[nid]["inputs"]["clip_name"] = conf["encoder"]
        notes.append(f"clip_name -> {conf['encoder']}")

    # Two VAELoaders: video and audio. Only the video one varies by profile,
    # and the audio VAE is fp32 in every build, so match on the name we were
    # handed rather than on node order, which the template is free to change.
    for nid in _find_by_class(graph, "VAELoader"):
        if "audio" in str(graph[nid]["inputs"].get("vae_name", "")):
            continue
        graph[nid]["inputs"]["vae_name"] = conf["video_vae"]
        notes.append(f"vae_name -> {conf['video_vae']}")

    for nid in _find_by_class(graph, "BasicScheduler"):
        graph[nid]["inputs"]["steps"] = conf["steps"]
        notes.append(f"steps -> {conf['steps']}")

    for nid in _find_by_class(graph, "LoraLoaderModelOnly"):
        if conf["lora"] is None:
            _bypass(graph, nid, "model")
            notes.append("dropped the turbo LoRA")
        else:
            graph[nid]["inputs"]["lora_name"] = conf["lora"]
            notes.append(f"lora_name -> {conf['lora']}")

    return notes


def prune(graph: Dict[str, Any], object_info: Dict[str, Any]) -> List[str]:
    """Drop everything that cannot reach an output node."""
    roots = [nid for nid, n in graph.items() if object_info.get(n["class_type"], {}).get("output_node")]
    if not roots:
        raise ConvertError("template has no output node (expected a SaveVideo)")
    keep: set = set()
    stack = list(roots)
    while stack:
        nid = stack.pop()
        if nid in keep or nid not in graph:
            continue
        keep.add(nid)
        for value in graph[nid]["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                stack.append(value[0])
    dropped = sorted(set(graph) - keep)
    for nid in dropped:
        del graph[nid]
    broken = {nid: n["_error"] for nid, n in graph.items() if "_error" in n}
    if broken:
        raise ConvertError("; ".join(f"{nid}: {err}" for nid, err in broken.items()))
    return dropped


def renumber(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Give nodes short numeric ids, like a real API export."""
    order = sorted(graph)
    ids = {old: str(i + 1) for i, old in enumerate(order)}
    out: Dict[str, Any] = {}
    for old in order:
        node = graph[old]
        inputs = {}
        for name, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and value[0] in ids:
                inputs[name] = [ids[value[0]], value[1]]
            else:
                inputs[name] = value
        out[ids[old]] = {**node, "inputs": inputs}
    return out


def validate(graph: Dict[str, Any], object_info: Dict[str, Any]) -> None:
    for nid, node in graph.items():
        class_type = node["class_type"]
        present = set(node["inputs"])
        groups = {str(k).split(".")[0] for k in present}
        missing = [
            r for r in _required_inputs(class_type, object_info)
            if r not in present and r not in groups
        ]
        if missing:
            raise ConvertError(f"node {nid} ({class_type}) is missing required inputs: {missing}")
        for name, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                if value[0] not in graph:
                    raise ConvertError(f"node {nid} ({class_type}).{name} links to missing node {value[0]}")


# --------------------------------------------------------------------------- #
# mapping.json
# --------------------------------------------------------------------------- #
def build_mapping(graph: Dict[str, Any], object_info: Dict[str, Any]) -> Dict[str, Any]:
    sets: List[Dict[str, Any]] = []
    images: List[Dict[str, Any]] = []

    for class_type, fields in PATCH_TARGETS.items():
        for nid in _find_by_class(graph, class_type):
            for field, placeholder in fields.items():
                if field in graph[nid]["inputs"]:
                    sets.append({"node": nid, "field": field, "value": placeholder})

    # Image inputs: follow the H3 node's first_frame/last_frame to the LoadImage
    # that feeds it, because that is the node whose filename we overwrite.
    for class_type in ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"):
        for nid in _find_by_class(graph, class_type):
            for field, which in IMAGE_INPUTS.items():
                ref = graph[nid]["inputs"].get(field)
                if not isinstance(ref, list):
                    continue
                src = graph.get(ref[0])
                if src and "image" in src["inputs"]:
                    images.append(
                        {
                            "node": ref[0],
                            "field": "image",
                            "from": which,
                            # No image for this slot -> drop the loader instead of
                            # queuing one that points at a file nobody uploaded.
                            "prune_if_missing": True,
                        }
                    )

    outputs = [nid for nid, n in graph.items() if object_info.get(n["class_type"], {}).get("output_node")]
    conf: Dict[str, Any] = {"set": sets, "images": images}
    if outputs:
        conf["output_node"] = outputs[0]
    return conf


def merge_mapping(mode: str, conf: Dict[str, Any]) -> Path:
    path = config.WORKFLOW_DIR / "mapping.json"
    data: Dict[str, Any] = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data[mode] = conf
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def convert(
    mode: str,
    object_info: Dict[str, Any],
    refresh: bool = False,
    profile: str = DEFAULT_PROFILE,
    draft: bool = False,
    steps: Optional[int] = None,
    lora: Optional[str] = None,
) -> Tuple[Path, Path]:
    conf = dict(PROFILES[profile])
    if draft:
        if not conf.get("draft_lora"):
            raise ConvertError(f"profile '{profile}' has no draft pass to build")
        conf["lora"] = conf["draft_lora"]
        conf["steps"] = conf["draft_steps"]
    # Explicit flags win, so you can test a LoRA or a step count without
    # inventing a profile for it.
    if steps is not None:
        conf["steps"] = steps
    if lora is not None:
        conf["lora"] = lora
    # The turbo switch inside the template gates the LoRA branch; a profile with
    # no LoRA needs it off so the graph routes straight from the UNETLoader.
    turbo = conf["lora"] is not None
    template = load_template(mode, refresh=refresh)
    flattener = _Flattener(template, object_info, overrides=TURBO_OVERRIDES if turbo else {})
    graph = flattener.run(template)

    for note in fold_constants(graph):
        print(f"  folded {note}")
    for note in literalize(graph, flattener.widget_defaults):
        print(f"  {note}")
    if mode == "i2v" and add_last_frame_loader(graph, object_info):
        print("  added a LoadImage for last_frame (first-and-last-frame mode)")
    dropped = prune(graph, object_info)
    if dropped:
        print(f"  pruned {len(dropped)} editor-only node(s)")
    graph = renumber(graph)
    for note in apply_profile(graph, conf):
        print(f"  {note}")
    validate(graph, object_info)

    wf_path = config.WORKFLOW_DIR / (f"{mode}.draft.json" if draft else f"{mode}.json")
    wf_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    # One mapping for both graphs: the draft differs only in the LoRA and the
    # step count, and the UI patches the same fields either way.
    map_path = merge_mapping(mode, build_mapping(graph, object_info))
    return wf_path, map_path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build ComfyUI API workflows for the H3 UI from the official templates."
    )
    ap.add_argument("modes", nargs="*", default=["t2v", "i2v"], choices=list(TEMPLATES) or None,
                    help="which modes to build (default: t2v i2v)")
    ap.add_argument("--refresh", action="store_true", help="re-download the cached templates")
    ap.add_argument("--profile", default=DEFAULT_PROFILE, choices=list(PROFILES),
                    help=f"which installed weight set to wire up (default: {DEFAULT_PROFILE})")
    ap.add_argument("--no-draft", action="store_true",
                    help="skip the fast draft graph (<mode>.draft.json)")
    ap.add_argument("--steps", type=int, default=None,
                    help="step count to bake in; match it to the LoRA (4-step LoRA -> 4)")
    ap.add_argument("--lora", default=None, metavar="FILE",
                    help="turbo LoRA filename as it sits in ComfyUI/models/loras")
    args = ap.parse_args(argv)

    print(f"ComfyUI: {config.COMFY_URL}")
    print(f"profile: {args.profile}")
    try:
        object_info = fetch_object_info()
    except ConvertError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    failed = False
    for mode in args.modes:
        print(f"\n[{mode}] {TEMPLATES[mode]}")
        try:
            wf_path, map_path = convert(
                mode, object_info, refresh=args.refresh, profile=args.profile,
                steps=args.steps, lora=args.lora,
            )
        except ConvertError as exc:
            print(f"  ERROR {exc}", file=sys.stderr)
            failed = True
            continue
        nodes = json.loads(wf_path.read_text(encoding="utf-8"))
        print(f"  wrote {wf_path.name} ({len(nodes)} nodes) and {map_path.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
