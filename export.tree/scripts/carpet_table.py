"""Write the xyz column and correct the spelling of tpl-MNI152NLin2009cAsym_desc-carpet_dseg.tsv.

xyz is the centre of mass of each label of tpl-MNI152NLin2009cAsym_res-02_desc-carpet_dseg.nii.gz,
in voxel indices (i, j, k) of that image, each rounded to the nearest whole number (halves up).
The table of November 2020 gave the same values for 109 of its 117 rows. Six names misspelled
the Harvard-Oxford names they copy (FSL's HarvardOxford-Cortical-Lateralized atlas, with commas
and parentheses dropped, as in the rest of the table), and four wrote "Middle temporal Gyrus" for
"Middle Temporal Gyrus"; they are corrected. Rows keep their order and lines end in LF.

Usage: python carpet_table.py TEMPLATE_DIR
"""

import sys
from pathlib import Path

import nibabel as nb
import numpy as np

SPELLING = {
    'Angylar': 'Angular',
    'Cortext': 'Cortex',
    'Supplmentary': 'Supplementary',
    'Subcalosal': 'Subcallosal',
    'temporal': 'Temporal',  # only in the four 'Middle temporal Gyrus' rows
}

tpl_dir = Path(sys.argv[1])
table = tpl_dir / 'tpl-MNI152NLin2009cAsym_desc-carpet_dseg.tsv'
image = nb.load(tpl_dir / 'tpl-MNI152NLin2009cAsym_res-02_desc-carpet_dseg.nii.gz')
labels = np.asanyarray(image.dataobj)
if labels.dtype.kind not in 'iu':
    raise SystemExit('the res-2 carpet image is not stored as integers')

lines = table.read_text().replace('\r\n', '\n').splitlines()
if lines[0].split('\t') != ['index', 'name', 'xyz']:
    raise SystemExit(f'{table.name}: unexpected header')
out, changed = [lines[0]], []
for line in lines[1:]:
    index, name, xyz = line.split('\t')
    voxels = np.argwhere(labels == int(index))
    if not len(voxels):
        raise SystemExit(f'{table.name}: label {index} has no voxels')
    centre = np.floor(voxels.mean(axis=0) + 0.5).astype(int)
    new_xyz = ', '.join(str(c) for c in centre)
    new_name = ' '.join(SPELLING.get(word, word) for word in name.split(' '))
    if (new_name, new_xyz) != (name, xyz):
        changed.append(f'{index}: {name!r} {xyz!r} -> {new_name!r} {new_xyz!r}')
    out.append(f'{index}\t{new_name}\t{new_xyz}')
if set(np.unique(labels)) != {int(row.split('\t')[0]) for row in out[1:]}:
    raise SystemExit(f'{table.name}: rows and image values differ')
table.write_text('\n'.join(out) + '\n')
print('\n'.join(changed))
