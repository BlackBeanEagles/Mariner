"""Download the paired raw MODD2 archives and inventory them before decoding."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import requests

from .acquire import RAW, ROOT

BASE = "https://data.vicos.si/borja/modd2_dataset/"
FILES = ("MODD2_annotations_v2.zip", "MODD2_video_data.zip")


def download(path: Path, get=requests.get):
    """Resume only when the remote ETag matches and range is respected."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".zip.part")
    tag = part.with_suffix(".etag")
    headers = {"Accept-Encoding": "identity"}
    start = 0
    if part.exists() and tag.exists():
        start = part.stat().st_size
        headers.update({"Range": f"bytes={start}-", "If-Range": tag.read_text()})
    with get(BASE + path.name, headers=headers, stream=True, timeout=(15, 120)) as r:
        r.raise_for_status()
        if r.status_code == 206:
            if not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                raise ValueError("Wrong resume offset")
        elif r.status_code == 200:
            start = 0
        else:
            raise ValueError(f"Unexpected HTTP response {r.status_code}")
        with part.open("ab" if start else "wb") as out:
            tag.unlink(missing_ok=True)
            etag = r.headers.get("ETag", "")
            if etag and not etag.startswith("W/"):
                tag.write_text(etag)
            for chunk in r.iter_content(2**20):
                out.write(chunk)
    with ZipFile(part) as z:
        bad = z.testzip()
        if bad:
            raise BadZipFile(bad)
    part.rename(path)
    tag.unlink(missing_ok=True)


def inventory(path: Path, out: Path):
    """List members without executing or extracting unknown content."""
    with ZipFile(path) as z:
        members = {i.filename: i.file_size for i in z.infolist() if not i.is_dir()}
        if not members:
            raise ValueError("Empty archive")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    (out / (path.stem + ".json")).write_text(
        json.dumps(dict(archive=path.name, sha256=digest, members=members), indent=2)
    )
    return len(members)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RAW / "modd2")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    failed = []
    for name in FILES:
        target = args.folder / name
        try:
            download(target)
            logging.info(
                "%s has %d files", name, inventory(target, ROOT / "reports/modd2")
            )
        except (requests.RequestException, OSError, ValueError, BadZipFile) as exc:
            logging.error("%s: %s", name, exc)
            failed.append(name)
    if failed:
        raise SystemExit("Missing or invalid archives: " + ", ".join(failed))
