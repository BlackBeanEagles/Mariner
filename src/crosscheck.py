"""Audit AP against the official Python COCO evaluator on identical predictions."""

import json
import sys
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from .metrics import calculate
from .prepare import OUT


def xywh(box):
    x, y, r, b = box[:4]
    return [x, y, r - x, b - y]


def verify(name):
    pred = json.loads((OUT / name / "predictions.json").read_text())
    truth = {
        row["id"]: row["objects"]
        for row in json.loads((OUT / "sample.json").read_text())
    }
    gt = {key: truth[key] for key in pred}
    coco = COCO()
    images = []
    anns = []
    det = []
    for image_id, (key, targets) in enumerate(gt.items(), 1):
        images.append(dict(id=image_id, file_name=key + ".jpg", width=1278, height=958))
        for obj in targets:
            box = xywh(obj["box"])
            anns.append(
                dict(
                    id=len(anns) + 1,
                    image_id=image_id,
                    category_id=1,
                    bbox=box,
                    area=box[2] * box[3],
                    iscrowd=0,
                )
            )
        for p in pred[key]:
            det.append(dict(image_id=image_id, category_id=1, bbox=xywh(p), score=p[4]))
    coco.dataset = dict(
        images=images, annotations=anns, categories=[dict(id=1, name="obstacle")]
    )
    coco.createIndex()
    evaluator = COCOeval(coco, coco.loadRes(det), "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    reference = calculate(gt, pred)
    actual = dict(mAP50=float(evaluator.stats[1]), mAP50_95=float(evaluator.stats[0]))
    for field, value in actual.items():
        np.testing.assert_allclose(reference[field], value, rtol=0, atol=1e-9)
    (OUT / name / "coco_check.json").write_text(json.dumps(actual, indent=2))
    print(name, "matches COCO", actual)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["split_b", "split_a", "coco_baseline"]:
        verify(name)
