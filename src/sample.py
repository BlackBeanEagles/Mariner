"""Sample 18 uniformly spaced left frames per sequence in six temporal triplets."""
import copy
from pathlib import Path
import numpy as np
from .fetch import DIR, GT, VIDEO, SIZE, ZipFile, cf, get, io


def members():
    with ZipFile(DIR/VIDEO) as z, ZipFile(DIR/GT) as labels:
        annotations={(p.split('/')[1],Path(p).stem) for p in labels.namelist() if p.endswith('L.mat')}
        groups={}
        for info in z.infolist():
            p=Path(info.filename)
            if p.name.endswith('L.jpg') and (p.parts[1],p.stem) in annotations:
                groups.setdefault(p.parts[1],[]).append(info)
        assert len(groups)==28
        picks=[]
        for seq,items in sorted(groups.items()):
            items.sort(key=lambda item:item.filename)
            for center in np.linspace(0.08,0.92,6):
                for offset in (-3,0,3):
                    picks.append(items[int(center*len(items))+offset])
        return picks


def save(info):
    p=Path(info.filename)
    dest=DIR/p.parts[1]/p.name
    dest.parent.mkdir(exist_ok=True)
    off=info.header_offset+SIZE-(DIR/VIDEO).stat().st_size
    block=get(VIDEO,off,off+info.compress_size+512,SIZE)
    item=copy.copy(info)
    item.header_offset=0
    item._end_offset=len(block)
    with ZipFile(DIR/VIDEO) as z:
        original=z.fp
        try:
            z.fp=io.BytesIO(block)
            data=z.read(item)
        finally:
            z.fp=original
    dest.write_bytes(data)


if __name__=='__main__':
    work=members()
    with cf.ThreadPoolExecutor(10) as pool:
        jobs=[pool.submit(save,x) for x in work]
        for job in cf.as_completed(jobs):
            job.result()
