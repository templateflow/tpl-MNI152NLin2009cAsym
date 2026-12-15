"""Copy a gzipped NIfTI-1 label image with its voxels stored as TemplateFlow 2.0 stores labels.

Discrete segmentations (``*_dseg.nii.gz``) are stored as int16 and masks (``*_mask.nii.gz``)
as uint8, both without scaling (scl_slope and scl_inter 0). The value of each voxel is its
value as read (stored value times scl_slope plus scl_inter, when the file is scaled), rounded
to the nearest whole number; the script stops if any value read is more than 1e-4 from a
whole number, or if a whole number does not fit the new type. Nothing else changes: the header
keeps every other field (grid, description) and any extension, and the voxels keep their order.
Only the datatype and bitpix fields, the two scaling fields, the voxel bytes and, with
``--codes N``, the qform and sform codes differ.

Usage: python set_storage.py [--codes N] IN_FILE OUT_FILE
"""

import gzip
import math
import struct
import sys

import numpy as np

TYPES = {2: 'u1', 4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 256: 'i1', 512: 'u2', 768: 'u4'}

args = sys.argv[1:]
codes = None
if args[0] == '--codes':
    codes = int(args[1])
    args = args[2:]
src, out = args
if src.endswith('_dseg.nii.gz'):
    datatype, bitpix, code = 4, 16, 'i2'
elif src.endswith('_mask.nii.gz'):
    datatype, bitpix, code = 2, 8, 'u1'
else:
    raise SystemExit(f'{src}: neither a dseg nor a mask image')

with gzip.open(src, 'rb') as f:
    raw = f.read()
order = next((o for o in '<>' if struct.unpack(f'{o}i', raw[:4])[0] == 348), None)
if order is None or raw[344:348] != b'n+1\0':
    raise SystemExit(f'{src}: not a single-file NIfTI-1 image')

dim = struct.unpack(f'{order}8h', raw[40:56])
old_type, = struct.unpack(f'{order}h', raw[70:72])
vox_offset = int(struct.unpack(f'{order}f', raw[108:112])[0])
slope, inter = struct.unpack(f'{order}ff', raw[112:120])
if slope == 0.0 or math.isnan(slope):
    slope, inter = 1.0, 0.0
if math.isnan(inter):
    inter = 0.0

count = math.prod(dim[1:dim[0] + 1])
old = np.dtype(order + TYPES[old_type])
end = vox_offset + count * old.itemsize
if len(raw) != end:
    raise SystemExit(f'{src}: {len(raw) - end} bytes after the voxel data')
values = np.frombuffer(raw, dtype=old, count=count, offset=vox_offset).astype('f8')
values = values * np.float64(np.float32(slope)) + np.float64(np.float32(inter))
whole = np.round(values)
off = np.abs(values - whole).max()
if off > 1e-4:
    raise SystemExit(f'{src}: values {off:g} away from a whole number')
info = np.iinfo(code)
if whole.min() < info.min or whole.max() > info.max:
    raise SystemExit(f'{src}: values that {np.dtype(code).name} does not hold')
new = whole.astype(order + code)

header = bytearray(raw[:vox_offset])
header[70:74] = struct.pack(f'{order}hh', datatype, bitpix)
header[112:120] = struct.pack(f'{order}ff', 0.0, 0.0)
if codes is not None:
    header[252:256] = struct.pack(f'{order}hh', codes, codes)
with open(out, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
    g.write(bytes(header) + new.tobytes())
print(f'{src}: {old.name} (slope {slope:g}, inter {inter:g}) -> {np.dtype(code).name};'
      f' largest rounding {off:.3g}; values {np.unique(new).size}')
