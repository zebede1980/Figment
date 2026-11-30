"""Workflow files: a ComfyUI API graph plus the parameters the app may fill in.

"$name" as a whole input value is replaced by that parameter. An input whose parameter is None is dropped,
and a node carrying "_if": "name" is dropped (with every link to it) when that parameter is empty.
"""
import json
from pathlib import Path


def load_all(folder: Path) -> dict:
    out = {}
    for f in sorted(folder.glob("*.json")):
        w = json.loads(f.read_text(encoding="utf8"))
        out[w["id"]] = w
    return out


def fill(workflow: dict, **given) -> dict:
    unknown = set(given) - set(workflow["params"])
    if unknown:
        raise KeyError(f"{workflow['id']} has no parameter {', '.join(sorted(unknown))}")
    params = {**workflow["params"], **given}
    nodes = {k: n for k, n in workflow["graph"].items() if "_if" not in n or params.get(n["_if"])}
    graph = {}
    for key, node in nodes.items():
        inputs = {}
        for name, value in node["inputs"].items():
            if isinstance(value, str) and value.startswith("$") and value[1:] in params:
                value = params[value[1:]]
                if value is None:
                    continue
            elif isinstance(value, list) and len(value) == 2 and value[0] in workflow["graph"] and value[0] not in nodes:
                continue
            inputs[name] = value
        graph[key] = {"class_type": node["class_type"], "inputs": inputs}
    return graph


def options(spec) -> list | None:
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1:
        return spec[1].get("options")
    return None


def problems(workflow: dict, object_info: dict) -> list[str]:
    """What this ComfyUI lacks to run the workflow: missing nodes and missing model files."""
    out = []
    for node in workflow["graph"].values():
        cls = node["class_type"]
        info = object_info.get(cls)
        if info is None:
            out.append(f"node {cls}")
            continue
        specs = {**info["input"].get("required", {}), **info["input"].get("optional", {})}
        for name, value in node["inputs"].items():
            if not isinstance(value, str) or value.startswith("$") or name not in specs:
                continue
            opts = options(specs[name])
            if opts is not None and value not in opts and value.endswith((".safetensors", ".gguf", ".ckpt", ".pt")):
                out.append(f"model {value}")
    return sorted(set(out))
