"""Copy the MIAL67ThalamicNuclei probabilities of the authors' Zenodo record onto this template's grid.

The authors distribute Thalamus_Nuclei-HCP-4DSPAMs.nii.gz (https://doi.org/10.5281/zenodo.1405484,
version 1.0; md5 53d7de7b2bdbde13eaeac7df489c2a90): 14 volumes, float32, on a 197 x 233 x 189
grid of 1 mm voxels with origin (-98, -134, -72). This template's res-1 grid has the same voxel
size and axes, with origin (-96, -132, -78), so its voxel (i, j, k) is the record's voxel
(i + 2, j + 2, k - 6): the volumes are copied by that offset, with no interpolation, and voxels
outside the record's grid are 0. The record holds no non-zero value outside the template's grid.

The copy of March 2024 held the same values except in volumes 8 to 14, where 72 to 212 voxels
each held tiny positive values (2e-16 to 6e-15) that the record does not have. Only the voxel
values change: the header and every other byte of the file stay as they are.

Usage: python restore_mial67_probseg.py ZENODO_FILE TEMPLATE_FILE
"""

import gzip
import hashlib
import math
import os
import struct
import sys

import nibabel as nb
import numpy as np

MD5 = '53d7de7b2bdbde13eaeac7df489c2a90'
OFFSET = (2, 2, -6)

src, out = sys.argv[1:3]
if hashlib.md5(open(src, 'rb').read()).hexdigest() != MD5:
    raise SystemExit(f'{src}: not the record\'s file (md5 {MD5})')
zen = nb.load(src)
z = np.asanyarray(zen.dataobj)
if zen.get_data_dtype() != np.float32 or z.shape != (197, 233, 189, 14):
    raise SystemExit(f'{src}: unexpected type or shape')

with gzip.open(out, 'rb') as f:
    raw = f.read()
order = next(o for o in '<>' if struct.unpack(f'{o}i', raw[:4])[0] == 348)
dim = struct.unpack(f'{order}8h', raw[40:56])
shape = dim[1:dim[0] + 1]
if struct.unpack(f'{order}h', raw[70:72])[0] != 16 or tuple(shape) != (193, 229, 193, 14):
    raise SystemExit(f'{out}: not a float32 193 x 229 x 193 x 14 image')
offset = int(struct.unpack(f'{order}f', raw[108:112])[0])
tpl = nb.load(out)
if not np.allclose(tpl.affine, zen.affine @ np.array(
        [[1, 0, 0, OFFSET[0]], [0, 1, 0, OFFSET[1]], [0, 0, 1, OFFSET[2]], [0, 0, 0, 1]])):
    raise SystemExit('the two grids are not offset by (2, 2, -6) voxels')

new = np.zeros(shape, dtype=np.float32)
src_box = tuple(slice(max(o, 0), min(o + n, m)) for o, n, m in zip(OFFSET, shape[:3], z.shape[:3]))
dst_box = tuple(slice(s.start - o, s.stop - o) for s, o in zip(src_box, OFFSET))
new[dst_box] = z[src_box]
outside = z.copy()
outside[src_box] = 0
if outside.any():
    raise SystemExit(f'{src}: non-zero values outside the template grid')

data = new.astype(order + 'f4').tobytes(order='F')
if len(raw) != offset + len(data):
    raise SystemExit(f'{out}: bytes after the voxel data')
old = np.frombuffer(raw, dtype=order + 'f4', offset=offset).reshape(shape, order='F')
print('voxels changed per volume:', [int((old[..., v] != new[..., v]).sum()) for v in range(shape[3])])
tmp = out + '.tmp'
with open(tmp, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
    g.write(raw[:offset] + data)
os.replace(tmp, out)
