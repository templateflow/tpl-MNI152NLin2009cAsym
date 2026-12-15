"""Set the display range (cal_min, cal_max) of a gzipped NIfTI-1 image to the range of its values.

cal_min and cal_max only tell viewers which values to show as black and white. The res-2
fMRIPrep boldref carried -144.6 and 1680.8, while its values run from 0 to 1351.6. This
script writes the minimum and maximum of the values as read and changes no other byte of the
header or the data.

Usage: python set_cal_range.py FILE
"""

import gzip
import os
import struct
import sys

import nibabel as nb
import numpy as np

path = sys.argv[1]
values = nb.load(path).get_fdata()
lo, hi = float(np.min(values)), float(np.max(values))
with gzip.open(path, 'rb') as f:
    raw = f.read()
order = next(o for o in '<>' if struct.unpack(f'{o}i', raw[:4])[0] == 348)
old = struct.unpack(f'{order}ff', raw[124:132])
header = bytearray(raw[:352])
header[124:132] = struct.pack(f'{order}ff', hi, lo)  # cal_max, then cal_min
tmp = path + '.tmp'
with open(tmp, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
    g.write(bytes(header) + raw[352:])
os.replace(tmp, path)
print(f'{path}: cal_min {old[1]:g} -> {lo:g}, cal_max {old[0]:g} -> {hi:g}')
