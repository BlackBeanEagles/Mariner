"""Export only the recorded validation-selected Split B checkpoint."""

import json
from pathlib import Path
import onnx
from .runtime import YOLO
from .evidence import checksum

PT = Path("runs/split_b/weights/best.pt")
GRAPH = PT.with_suffix(".onnx")
OUT = Path("reports/phase5")


def check_source():
    entries = json.loads(Path("reports/checkpoint_hashes.json").read_text())
    expected = next(e["best"] for e in entries if e["name"] == "split_b")
    if checksum(PT) != expected:
        raise ValueError("Unexpected checkpoint")


def export():
    check_source()
    net = YOLO(PT)
    if net.names != {0: "obstacle"}:
        raise ValueError(net.names)
    path = Path(
        net.export(
            format="onnx",
            imgsz=640,
            batch=1,
            device="cpu",
            half=False,
            opset=17,
            dynamic=False,
            simplify=False,
            nms=False,
        )
    )
    if not GRAPH.samefile(path):
        raise ValueError(path)
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)

    def describe(tensor):
        spec = tensor.type.tensor_type
        return dict(
            name=tensor.name,
            dtype=onnx.TensorProto.DataType.Name(spec.elem_type),
            shape=[dim.dim_value for dim in spec.shape.dim],
        )

    meta = dict(
        source=str(PT),
        checkpoint_sha256=checksum(PT),
        onnx_sha256=checksum(path),
        bytes=path.stat().st_size,
        opset=model.opset_import[0].version,
        inputs=list(map(describe, model.graph.input)),
        outputs=list(map(describe, model.graph.output)),
        nms=False,
        classes=["obstacle"],
        onnx_version=onnx.__version__,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "export.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    export()
