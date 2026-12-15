"""Write the T1w, T2w and PD averages of tpl-MNI152NLin2009cAsym (res-1, res-2) from the MNI's files.

The MNI's NIfTI distribution (mni_icbm152_nlin_asym_09c_nifti.zip, June 2010) stores each 1 mm
average as int16 with its own scaling; read, its values x run from about -0.03 to about 100.
TemplateFlow's files of 2018 held round(1e4 * (x - min) / (max - min)): the same images on a
0 to 10000 scale, rounded to whole numbers, and their 2 mm versions were a trilinear
resampling of them.

This script keeps that scale without the rounding. For res-1 it computes
y = 1e4 * (x - min) / (max - min), with min and max of the MNI's image, and stores
round(y / slope) as int16 with scl_slope = max(y) / 32767 (that is, 10000 / 32767) and
scl_inter 0: the file reads as y within half a step (0.15). For res-2 it interpolates x at
each 2 mm voxel centre (centres fall halfway between those of the 1 mm grid) with a cubic
B-spline (scipy, order 3, 'mirror' boundary), maps the result with the same min and max,
sets values below 0 to 0 (the spline undershoots next to sharp edges) and stores it the same
way, with scl_slope = max / 32767 of the res-2 image (the spline can also overshoot 10000).

desc-brain_T1w (res-1, res-2) is the new T1w of that resolution with its voxels outside
desc-brain_mask set to 0: the same stored integers and scl_slope inside the mask.

Grid and affine follow the MNI's files (res-2: the same field of view with 2 mm voxels), with
sform and qform codes 4 (MNI152) and millimetre units. The script stops if the MNI's grid is not
the grid of the template's res-1 files, or if the template's res-2 grid is not the one it builds.

Usage: python rebuild_anatomicals.py MNI_DIR TEMPLATE_DIR
MNI_DIR holds mni_icbm152_{t1,t2,pd}_tal_nlin_asym_09c.nii from the zip above.
"""

import sys
from pathlib import Path

import nibabel as nb
import numpy as np
from nibabel.processing import resample_from_to

# res-2 voxel (i, j, k) is at 1 mm voxel (2i - 0.5, 2j - 0.5, 2k - 0.5)
HALF = np.array([[2.0, 0, 0, -0.5], [0, 2.0, 0, -0.5], [0, 0, 2.0, -0.5], [0, 0, 0, 1.0]])
I16 = np.iinfo(np.int16).max
TPL = 'tpl-MNI152NLin2009cAsym'

mni_dir, tpl_dir = Path(sys.argv[1]), Path(sys.argv[2])


def save(stored, slope, affine, descrip, out):
    hdr = nb.Nifti1Header()
    hdr.set_data_dtype(np.int16)
    nii = nb.Nifti1Image(stored.astype(np.int16), affine, hdr)
    nii.header.set_slope_inter(slope, 0.0)
    nii.header.set_sform(affine, 4)
    nii.header.set_qform(affine, 4)
    nii.header.set_xyzt_units(xyz='mm')
    nii.header['descrip'] = descrip.encode()[:80]
    out.unlink(missing_ok=True)
    nii.to_filename(out)
    print(out.name, f'slope {slope:.10g}', f'max {stored.max() * slope:.4f}')


def encode(y, name):
    slope = y[y > 0].max() / I16
    stored = np.round(y / slope)
    if stored.min() < 0 or stored.max() > I16:
        raise SystemExit(f'{name}: values outside what int16 holds with this slope')
    return stored, slope


t1w = {}
for mod, suffix in (('t1', 'T1w'), ('t2', 'T2w'), ('pd', 'PD')):
    src = mni_dir / f'mni_icbm152_{mod}_tal_nlin_asym_09c.nii'
    im = nb.as_closest_canonical(nb.load(src))
    x = im.get_fdata(dtype=np.float64)
    lo, hi = x.min(), x.max()

    ref1 = nb.load(tpl_dir / f'{TPL}_res-01_{suffix}.nii.gz')
    if ref1.shape != x.shape or not np.allclose(ref1.affine, im.affine):
        raise SystemExit(f'{src.name}: not on the grid of the res-1 files')
    stored1, slope1 = encode(1e4 * (x - lo) / (hi - lo), src.name)
    save(stored1, slope1, im.affine, f'1e4*(x-min)/(max-min) of {src.name}',
         tpl_dir / f'{TPL}_res-01_{suffix}.nii.gz')

    shape2 = tuple((n + 1) // 2 for n in x.shape)
    affine2 = im.affine @ HALF
    ref2 = nb.load(tpl_dir / f'{TPL}_res-02_{suffix}.nii.gz')
    if ref2.shape != shape2 or not np.allclose(ref2.affine, affine2):
        raise SystemExit(f'{TPL}_res-02_{suffix}: not the 2 mm grid this script builds')
    z = resample_from_to(nb.Nifti1Image(x, im.affine), (shape2, affine2), order=3, mode='mirror')
    y2 = np.clip(1e4 * (z.get_fdata() - lo) / (hi - lo), 0, None)
    stored2, slope2 = encode(y2, src.name)
    save(stored2, slope2, affine2, f'B-spline at 2 mm; 1e4*(x-min)/(max-min) of {src.name}',
         tpl_dir / f'{TPL}_res-02_{suffix}.nii.gz')
    if suffix == 'T1w':
        t1w = {'01': (stored1, slope1, im.affine), '02': (stored2, slope2, affine2)}

for res, (stored, slope, affine) in t1w.items():
    mask = nb.load(tpl_dir / f'{TPL}_res-{res}_desc-brain_mask.nii.gz')
    if mask.shape != stored.shape or not np.allclose(mask.affine, affine):
        raise SystemExit(f'res-{res} desc-brain_mask: not on the T1w grid')
    inside = mask.get_fdata() > 0.5
    save(np.where(inside, stored, 0), slope, affine, f'res-{res} T1w x desc-brain_mask',
         tpl_dir / f'{TPL}_res-{res}_desc-brain_T1w.nii.gz')
