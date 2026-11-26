#!/usr/bin/env python3
"""Exercise SDXL gallery payloads through the tagged workflow loader."""

from pathlib import Path
import sys

WORKER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKER / "src"))

from pipeline.loader import load_stage

WORKFLOWS = WORKER.parent / "workflows"
FILES = {"in_video": "/tmp/dummy/in_video.mp4", "in_style_ref": "/tmp/dummy/in_style_ref.png"}


def test_sdxl_style_payloads():
    anime = "SDXL_AnimeArt.safetensors"
    vintage = "SDXL_Vintage_VHS.safetensors"
    cases = (
        ({}, (anime, 1, 1)),
        ({"style_lora": vintage, "lora_strength": 0.65}, (vintage, 0.65, 0.65)),
        ({"style_lora": vintage, "lora_strength": 0}, (vintage, 0, 0)),
        ({"style_lora": "", "lora_strength": 0}, (anime, 0, 0)),
        ({"style_lora": "  ", "lora_strength": 0.65}, (anime, 0, 0)),
        ({"style_lora": None}, (anime, 0, 0)),
    )
    for workflow in ("generate_animatediff", "generate_reversenoise"):
        for params, expected in cases:
            graph, _ = load_stage(WORKFLOWS / f"{workflow}.json", "generate", "test", params, FILES,
                                  prev_output="/tmp/dummy/prev.mp4")
            node, = (node for node in graph.values() if node["class_type"] == "LoraLoader"
                     and "{style_lora}" in node.get("_meta", {}).get("title", ""))
            inputs = node["inputs"]
            actual = inputs["lora_name"], inputs["strength_model"], inputs["strength_clip"]
            assert actual == expected, (workflow, params, actual, expected)


if __name__ == "__main__":
    test_sdxl_style_payloads()
    print("OK: Evolve and Trace default, named, zero-strength, and cleared styles")
