# MARINER AI | CV-1

Phase 1 is blocked on downloading [MODD2](https://data.vicos.si/borja/viamaro/index.html). The revised RSKD brief permits this replacement for MODD v1. No benchmark results exist yet.

## Inspect the data

Run **inspect.cmd** on Windows with internet access and enough space for both raw ZIPs. It uses the local Python 3.12 installation or a project .venv. For a fresh environment install requirements.txt with Python 3.12, selecting the PyTorch CUDA 12.1 wheels for GPU work. The OpenCV pin is a NumPy 1.x compatible option for fresh installs. The existing machine has 4.12.0.88.

The equivalent commands from the project root are

```powershell
python -m unittest discover -s tests -v
python -m src.modd2
python -m src.inspect_modd2
```

Already downloaded both files? Use the same --folder argument on the last two commands, pointing to their directory. The default is data/original/modd2. The expected raw files are [MODD2_video_data.zip](https://data.vicos.si/borja/modd2_dataset/MODD2_video_data.zip) and [MODD2_annotations_v2.zip](https://data.vicos.si/borja/modd2_dataset/MODD2_annotations_v2.zip). Keep raw and rectified releases separate. Downloads resume when the server supports byte ranges and provides a strong ETag. Checksums record local provenance.

## Review before conversion

The [authors' paths](https://github.com/bborja/modd/blob/master/get_paths.m) and [visualizer](https://github.com/bborja/modd/blob/master/modd2_visualize_frame.m) guide the expected layout. Use left frames only. Match sequence and original eight-digit frame ID across frames and ground_truth. Raw corner coordinates are displayed directly for diagnosis. Cyan indicates largeobjects and orange smallobjects. These labels describe water-edge relationships and should be kept separate from pixel-area bins.

Check reports/modd2 for archive inventories, schema, issues, per-frame and per-object CSVs, per-sequence summaries and 20 random previews. The published expectations are 28 sequences and 11,675 stereo pairs. Inspect any mismatches, unusual coordinates, and empty frames. Verify origin and endpoint conventions on the actual files before converting. The stride-three flag is provisional. Review brief appearances and grayscale differences before fixing the sample.

Keep all dataset images local. For future failure analysis use sequence ID, frame number and caption in the README, with local images for the walkthrough. The comparison will use class 0 obstacle, a frozen COCO boat baseline and independent YOLOv8n initializations for random-frame and sequence splits. Report unseen-sequence results first. The original MODD v1 modules are retained separately.
