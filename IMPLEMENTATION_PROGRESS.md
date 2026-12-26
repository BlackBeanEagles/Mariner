# MARINER AI • CV-1 implementation record

26 December 2026. Active copy is in the Codex outputs folder. Older Desktop copy remains unchanged.

| Task | Status | Execution and evidence |
|---|---|---|
| Runtime | COMPLETED | python -m src.runtime confirmed CUDA 12.1, PyTorch 2.5.1 and RTX 4060 Laptop GPU. Created .yolo/Ultralytics inside the project after the default fallback denied writes. |
| Acquisition | COMPLETED | Original MODD timed out. RSKD permitted MODD2. Earlier network restrictions were lifted for this run. The raw video transfer was too slow and stopped. python -m src.fetch retrieved matching rectified annotations and central directory. Expanded the ZIP tail after the first 2.2 MB missed part of the directory. python -m src.sample downloaded selected left JPEGs by range and validated CRC. Cached replay matched 504 SHA-256 values. |
| Audit | COMPLETED | python -m src.audit indexed 11,703 label files, matched 11,675 image IDs and decoded 504 selected images. Reviewed both grids. See reports/dataset_report.md. The real release stores XYWH, so the previous provisional raw-data parser was superseded. |
| Preparation | COMPLETED | python -m src.prepare and python -m src.check validated 816 boxes and six Ultralytics loaders. Verified YOLO preview and manifests. python -m unittest discover -s tests -v passed 14 tests after adding an exact-threshold test. |
| Baseline | COMPLETED | python -m src.benchmark coco_baseline plus src.evaluate.analyse measured 72 CPU predictions. Frozen class 8 matched 10 boxes at confidence 0.25. |
| Pilot | COMPLETED | python -m src.train pilot took 42.49 s. Box loss 1.83 to 1.42 in three epochs. No OOM. Estimated four minutes per full run. |
| Full training | COMPLETED | python -m src.train split_b then split_a. Separate processes, identical base weights. B took 214.75 s and A took 216.18 s. Epoch 18 selected for both. |
| Evaluation | COMPLETED | python -m src.benchmark split_b and split_a, then src.evaluate and src.crosscheck. B 44.62%, A 60.35%, baseline 13.14% mAP50. Both AP metrics matched pycocotools on every run. |

Additional checks completed with python -m src.evidence, src.diagnostics, src.gallery split_b and src.review. Compared saved configurations, weights, prediction IDs, and SHA-256 values. Verified five captioned examples in the local review. All four notebooks passed nbformat validation. The optional COCO package was installed under the scratch workspace for this independent check.

All training console logs remain in data/*.log locally. Versioned training CSVs and configuration snapshots are collected by src.evidence. No deployment work or public uploads.
