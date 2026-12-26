"""Fetch the annotated MODD v1 archive and extract without overwriting raw data."""

import argparse
import hashlib
import logging
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/original"
NAME = "modd_dataset1.0.zip"
URL = "https://vision.fe.uni-lj.si/RESEARCH/modd/" + NAME


def validate(archive: zipfile.ZipFile) -> None:
    """Reject traversal, duplicate Windows targets and wrong releases."""
    seen = set()
    count = total = 0
    for item in archive.infolist():
        p = PureWindowsPath(item.filename)
        if (
            p.anchor
            or ".." in p.parts
            or ":" in str(p)
            or p in seen
            or any(part.endswith((" ", ".")) for part in p.parts)
        ):
            raise ValueError(f"Unsafe or duplicate entry: {p}")
        seen.add(p)
        total += item.file_size
        count += p.name.lower() == "gt.mat" and "__MACOSX" not in p.parts
    if total > 8 * 1024**3 or count != 12:
        raise ValueError(
            f"Unexpected MODD archive: {count} gt.mat files, {total} bytes"
        )


def acquire(source: Path | None = None) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / "modd_v1"
    if dest.exists():
        raise FileExistsError(f"Inspect existing extraction at {dest}")
    path = source or RAW / NAME
    if source is None and not path.exists():
        logging.info("Fetching %s", URL)
        partial = path.with_suffix(".zip.part")
        with requests.get(URL, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with partial.open("wb") as out:
                for chunk in response.iter_content(1024**2):
                    out.write(chunk)
        with zipfile.ZipFile(partial) as archive:
            validate(archive)
        partial.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(dir=RAW) as tmp:
        validate(archive)
        folder = Path(tmp) / "extracted"
        archive.extractall(folder)
        folder.rename(dest)
    (RAW / "archive.sha256").write_text(f"{digest}  {path.name}\n")
    return dest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    try:
        logging.info("Extracted to %s", acquire(parser.parse_args().archive))
    except (requests.RequestException, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(str(exc)) from exc
