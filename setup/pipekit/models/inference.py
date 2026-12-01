"""
Inference family: what an FP32 ONNX pose model is, for calib-check now and the FP32 evaluation
reference later. A ModelSpec is read from a model entry of an optimize YAML (models: <name>:),
the same entry that gives the optimize contract its normalization.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

ADAPTERS = ("yolov8_pose", "simcc")
COLOURS = ("rgb", "bgr")          # channel order the model expects (its training pipeline)


# keypoint index groups per layout; "body" = the COCO-17 body points every layout starts with
LAYOUTS: Dict[str, Dict[str, Tuple[int, ...]]] = {
    "coco17": {"body": tuple(range(17)), "ankles": (15, 16)},
    "halpe26": {"body": tuple(range(17)), "ankles": (15, 16), "feet": tuple(range(20, 26))},
    "wholebody133": {"body": tuple(range(17)), "ankles": (15, 16), "feet": tuple(range(17, 23)),
                     "face": tuple(range(23, 91)), "hands": tuple(range(91, 133))},
}
LAYOUT_SIZE = {"coco17": 17, "halpe26": 26, "wholebody133": 133}


@dataclass(frozen=True)
class ModelSpec:
    name: str                                   # model name in the optimize YAML
    onnx: Path                                  # source ONNX (the one the split was made from)
    adapter: str                                # yolov8_pose | simcc
    layout: str                                 # coco17 | halpe26 | wholebody133
    colour: str                                 # rgb | bgr, from the model's own pipeline (to_rgb)
    mean: Tuple[float, float, float]            # same normalization as the DFC model script
    std: Tuple[float, float, float]

    @classmethod
    def from_entry(cls, name: str, entry: Dict[str, Any], model_cache: Path) -> ModelSpec:
        missing = [k for k in ("onnx", "adapter", "layout", "colour", "normalization") if k not in entry]
        if missing:
            raise ValueError(f"model {name}: entry needs {missing} for FP32 inference")
        onnx = Path(entry["onnx"])
        if not onnx.is_absolute():
            onnx = Path(model_cache) / onnx
        spec = cls(name=name, onnx=onnx, adapter=str(entry["adapter"]), layout=str(entry["layout"]),
                   colour=str(entry["colour"]).lower(),
                   mean=tuple(float(v) for v in entry["normalization"]["mean"]),
                   std=tuple(float(v) for v in entry["normalization"]["std"]))
        if spec.adapter not in ADAPTERS:
            raise ValueError(f"model {name}: adapter {spec.adapter!r} not in {ADAPTERS}")
        if spec.colour not in COLOURS:
            raise ValueError(f"model {name}: colour {spec.colour!r} not in {COLOURS}")
        if spec.layout not in LAYOUTS:
            raise ValueError(f"model {name}: layout {spec.layout!r} not in {sorted(LAYOUTS)}")
        if len(spec.mean) != 3 or len(spec.std) != 3 or any(s <= 0 for s in spec.std):
            raise ValueError(f"model {name}: normalization needs 3 means and 3 positive stds")
        return spec

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "onnx": str(self.onnx), "adapter": self.adapter,
                "layout": self.layout, "colour": self.colour, "mean": list(self.mean), "std": list(self.std)}
                
