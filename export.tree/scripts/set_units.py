"""Set the spatial unit of gzipped NIfTI-1 images to millimetres, in place.

The seg-aseg images and the DiFuMo images of res-02 and res-03 left xyzt_units unknown (0),
so readers could not tell the unit of their voxel sizes, which are millimetres as in every
other image of the template. This script sets the spatial bits of xyzt_units to 2
(millimetres), keeps its time bits, and changes no other byte of the header or the data. It
stops on an image whose spatial unit is already set.

Usage: python set_units.py FILE [FILE ...]
"""

import gzip
import os
import shutil
import struct
import sys

for path in sys.argv[1:]:
    tmp = path + '.tmp'
    with gzip.open(path, 'rb') as src:
        header = bytearray(src.read(348))
        order = next((o for o in '<>' if struct.unpack(f'{o}i', header[:4])[0] == 348), None)
        if order is None or header[344:348] != b'n+1\0':
            raise SystemExit(f'{path}: not a single-file NIfTI-1 image')
        old = header[123]
        if old & 0x07:
            raise SystemExit(f'{path}: spatial unit already set (xyzt_units {old})')
        header[123] = (old & 0x38) | 2  # NIFTI_UNITS_MM; the time bits stay
        with open(tmp, 'wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
            g.write(bytes(header))
            shutil.copyfileobj(src, g, 1 << 24)
    os.replace(tmp, path)
    print(f'{path}: xyzt_units {old} -> {header[123]}')
