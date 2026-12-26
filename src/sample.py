"""Sample 18 uniformly spaced left frames per sequence in six temporal triplets."""

import struct
import zlib
from pathlib import Path
import numpy as np
from .fetch import DIR, GT, VIDEO, SIZE, ZipFile, cf, get


def members():
    with ZipFile(DIR / VIDEO) as z, ZipFile(DIR / GT) as labels:
        annotations = {
            (p.split("/")[1], Path(p).stem)
            for p in labels.namelist()
            if p.endswith("L.mat")
        }
        groups = {}
        for info in z.infolist():
            p = Path(info.filename)
            if p.name.endswith("L.jpg") and (p.parts[1], p.stem) in annotations:
                groups.setdefault(p.parts[1], []).append(info)
        assert len(groups) == 28
        picks = []
        for seq, items in sorted(groups.items()):
            items.sort(key=lambda item: item.filename)
            for center in np.linspace(0.08, 0.92, 6):
                for offset in (-3, 0, 3):
                    picks.append(items[int(center * len(items)) + offset])
        return picks


def save(info):
    p = Path(info.filename)
    dest = DIR / p.parts[1] / p.name
    dest.parent.mkdir(exist_ok=True)
    off = info.header_offset + SIZE - (DIR / VIDEO).stat().st_size
    block = get(VIDEO, off, off + info.compress_size + 512, SIZE)
    # ZIP local header ends in two uint16 lengths for the name and extra data.
    if block[:4] != b"PK\x03\x04" or info.compress_type != 8 or info.flag_bits:
        raise ValueError("Unexpected ZIP format")
    name_length, extra = struct.unpack_from("<HH", block, 26)
    if block[30 : 30 + name_length].decode("ascii") != info.filename:
        raise ValueError("ZIP member mismatch")
    begin = 30 + name_length + extra
    data = zlib.decompress(block[begin : begin + info.compress_size], -15)
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(info.filename)
    dest.write_bytes(data)


if __name__ == "__main__":
    work = members()
    with cf.ThreadPoolExecutor(10) as pool:
        jobs = [pool.submit(save, x) for x in work]
        for job in cf.as_completed(jobs):
            job.result()
