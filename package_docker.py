"""Make a private Docker build bundle using the same explicit files as .dockerignore."""

from hashlib import sha256
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def package():
    manifest = (ROOT / ".dockerignore").read_text().splitlines()
    inputs = [
        line[1:] for line in manifest if line.startswith("!") and not line.endswith("/")
    ]
    samples = ["samples/marker.jpg", "samples/marker.mp4"]
    files = (
        inputs
        + samples
        + [
            ".dockerignore",
            "Dockerfile",
            "compose.yaml",
            "gateway.conf",
            "start-docker.cmd",
            "DEPLOYMENT.md",
            "SERVICE.md",
            "tests/test_service.py",
            "reports/phase6/verification.json",
            "reports/phase8/verification.json",
            "reports/phase8/README.md",
            "reports/phase8/image_parity.csv",
            "service/__main__.py",
            "start-service.cmd",
            "package_docker.py",
        ]
    )
    meta = json.loads((ROOT / "reports/phase5/export.json").read_bytes())
    if (
        sha256((ROOT / "runs/split_b/weights/best.onnx").read_bytes()).hexdigest()
        != meta["onnx_sha256"]
    ):
        raise ValueError("Split B model hash mismatch")
    for name in files:
        path = ROOT / name
        if (
            not path.resolve().is_relative_to(ROOT)
            or not path.is_file()
            or (
                name not in samples
                and path.suffix.lower()
                in {".pt", ".jpg", ".jpeg", ".png", ".mp4", ".zip"}
            )
        ):
            raise ValueError(f"Unexpected bundle entry {name}")
    output = ROOT.parent / "MARINER-Docker.zip"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(set(files)):
            archive.write(ROOT / name, name)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise ValueError("Archive verification failed")
    print(
        output, output.stat().st_size, "bytes", sha256(output.read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    package()
