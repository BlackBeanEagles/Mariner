"""Read selected MODD2 members through validated HTTP range requests."""

import concurrent.futures as cf
import time
from zipfile import ZipFile
import requests
from .modd2 import BASE, RAW

DIR = RAW / "rect"
DIR.mkdir(exist_ok=True, parents=True)
VIDEO = "MODD2_video_data_rectified.zip"
GT = "MODD2_annotations_v2_rectified.zip"
SIZE = 1719572457
LABEL_BYTES = 7245134


def get(name, start, stop, total):
    cache = DIR / f"{name}.{start}-{stop}"
    if cache.exists() and cache.stat().st_size == stop - start:
        return cache.read_bytes()
    for attempt in range(5):
        try:
            r = requests.get(
                BASE + name,
                headers={"Range": f"bytes={start}-{stop - 1}"},
                timeout=(20, 60),
            )
            if (
                r.status_code != 206
                or r.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{total}"
                or len(r.content) != stop - start
            ):
                raise ValueError((r.status_code, r.headers))
            cache.write_bytes(r.content)
            print("received", name, start, len(r.content), flush=True)
            return r.content
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def metadata(name, size, start=0):
    def block(i):
        return get(name, i, min(i + 262144, size), size)

    with cf.ThreadPoolExecutor(6) as pool:
        content = b"".join(pool.map(block, range(start, size, 262144)))
    (DIR / name).write_bytes(content)
    with ZipFile(DIR / name) as z:
        print(len(z.namelist()), z.namelist()[:6])
        if not start and z.testzip():
            raise ValueError("Bad label CRC")


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(2) as pool:
        video = pool.submit(metadata, VIDEO, SIZE, SIZE - 2200000 - 12 * 262144)
        labels = pool.submit(metadata, GT, LABEL_BYTES)
        video.result()
        labels.result()
