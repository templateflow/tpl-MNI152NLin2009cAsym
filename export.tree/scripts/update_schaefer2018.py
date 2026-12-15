"""Bring the Schaefer2018 parcellations of this template to CBIG's labels of v0.14.3 and later.

CBIG renamed parcels on 2019-09-16 (release v0.14.3): "some of the Schaefer parcels have the
wrong label names, although the parcel boundaries are correct". In the 17-network
parcellations of 500, 600, 800 and 1000 parcels it also renumbered the parcels. TemplateFlow
added Schaefer2018 in May 2019, from CBIG's files of commit 698c6e3 (2019-05-07).

This script
1. writes the 16 tables (index, name, color) from CBIG's freeview_lut/*.txt of commit
   634f676630929a71297852d01dd92a287103e861 (2026-10-01);
2. renumbers the voxels of the 17-network 500, 600, 800 and 1000 images: for each of them,
   CBIG's 1 mm images of 698c6e3 and 634f676 label the same voxels, and each old number maps
   to one new number; the script derives that map from the two CBIG images and stops when
   it is not one to one. Only the voxel values change: header, grid and every other byte of
   the NIfTI file stay as they are. The other 24 images are the same in both CBIG versions.

Usage: python update_schaefer2018.py CBIG_698C6E3_DIR CBIG_634F676_DIR TEMPLATE_DIR
CBIG_*_DIR hold the files of stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/
Parcellations/MNI at each commit (the images directly, the tables under freeview_lut/).
"""

import gzip
import math
import struct
import sys
from pathlib import Path

import nibabel as nb
import numpy as np

TYPES = {2: 'u1', 4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 256: 'i1', 512: 'u2', 768: 'u4'}
SCALES = (100, 200, 300, 400, 500, 600, 800, 1000)
RENUMBERED = (500, 600, 800, 1000)

old_dir, new_dir, tpl_dir = (Path(p) for p in sys.argv[1:4])
tpl = tpl_dir.name


def label_map(old, new):
    """Map each old label to the new label of the same voxels; stop unless one to one."""
    a = np.asanyarray(nb.load(old).dataobj).astype(np.int64).ravel()
    b = np.asanyarray(nb.load(new).dataobj).astype(np.int64).ravel()
    if not np.array_equal(a > 0, b > 0):
        raise SystemExit(f'{new.name}: labels other voxels than {old.name}')
    pairs = np.unique(np.stack([a[a > 0], b[b > 0]]), axis=1)
    if len(np.unique(pairs[0])) != pairs.shape[1] or len(np.unique(pairs[1])) != pairs.shape[1]:
        raise SystemExit(f'{new.name}: not a one-to-one renumbering of {old.name}')
    lut = np.arange(max(a.max(), b.max()) + 1)
    lut[pairs[0]] = pairs[1]
    return lut


def renumber(path, lut):
    """Rewrite the voxel values of a gzipped NIfTI-1 file through lut, keeping every other byte."""
    with gzip.open(path, 'rb') as f:
        raw = f.read()
    order = next(o for o in '<>' if struct.unpack(f'{o}i', raw[:4])[0] == 348)
    dim = struct.unpack(f'{order}8h', raw[40:56])
    dtype = np.dtype(order + TYPES[struct.unpack(f'{order}h', raw[70:72])[0]])
    offset = int(struct.unpack(f'{order}f', raw[108:112])[0])
    count = math.prod(dim[1:dim[0] + 1])
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
    if len(raw) != offset + count * dtype.itemsize:
        raise SystemExit(f'{path}: bytes after the voxel data')
    new = lut[data.astype(np.int64)].astype(dtype)
    path.unlink()
    with open(path, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
        g.write(raw[:offset] + new.tobytes())
    return int((new != data).sum())


for scale in SCALES:
    for networks in (7, 17):
        lut_txt = new_dir / 'freeview_lut' / f'Schaefer2018_{scale}Parcels_{networks}Networks_order.txt'
        rows = []
        for line in lut_txt.read_text().splitlines():
            index, name, r, g, b, _ = line.split('\t')
            rows.append(f'{index}\t{name}\t#{int(r):02x}{int(g):02x}{int(b):02x}')
        table = tpl_dir / f'{tpl}_atlas-Schaefer2018_desc-{scale}Parcels{networks}Networks_dseg.tsv'
        table.write_text('index\tname\tcolor\n' + '\n'.join(rows) + '\n')
        print(table.name, len(rows), 'rows')

for scale in RENUMBERED:
    stem = f'Schaefer2018_{scale}Parcels_17Networks_order_FSLMNI152'
    lut = label_map(old_dir / f'{stem}_1mm.nii.gz', new_dir / f'{stem}_1mm.nii.gz')
    lut2 = label_map(old_dir / f'{stem}_2mm.nii.gz', new_dir / f'{stem}_2mm.nii.gz')
    if not np.array_equal(lut[:len(lut2)], lut2[:len(lut)]):
        raise SystemExit(f'{stem}: the 1 mm and 2 mm maps differ')
    for image in sorted(tpl_dir.glob(f'{tpl}_res-*_atlas-Schaefer2018_desc-{scale}Parcels17Networks_dseg.nii.gz')):
        print(image.name, renumber(image, lut), 'voxels renumbered')
