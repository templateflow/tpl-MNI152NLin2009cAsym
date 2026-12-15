# Schaefer2018 in MNI152NLin2009cAsym

The local-global parcellations of Schaefer et al. (2018) divide the cerebral cortex into 100 to 1000
parcels, each named after the network of Yeo et al. (2011), out of 7 or 17, that it matches; its
global description is `tf::docs/atlases/Schaefer2018.md`.

## Files

- `atlas-Schaefer2018_seg-{7n,17n}_scale-{100,200,300,400,500,600,800,1000}_res-{1,2}_dseg.nii.gz`:
  the parcellations into 100, 200, 300, 400, 500, 600, 800 and 1000 parcels, matched with 7
  (`seg-7n`) or 17 (`seg-17n`) networks, on the 1 mm grid (193 x 229 x 193) and the 2 mm grid (97 x
  115 x 97) of the template: 32 images, stored as int16, with 0 for the background and 1 to N for
  the parcels. Before TemplateFlow 2.0 they were named `desc-<N>Parcels<K>Networks`.
- `atlas-Schaefer2018_seg-{7n,17n}_scale-<N>_dseg.tsv`: one table per parcellation (16), with one
  row per parcel and the columns `index`, `name` and `color`. They are CBIG's FreeSurfer colour
  tables of commit 634f676
  (`stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/freeview_lut/Schaefer2018_<N>Parcels_<K>Networks_order.txt`
  in https://github.com/ThomasYeoLab/CBIG, at 634f676630929a71297852d01dd92a287103e861), with the
  colour written as `#rrggbb`.
- `atlas-Schaefer2018_description.json` and the row `atlas-Schaefer2018` of
  `tpl-MNI152NLin2009cAsym_atlases.tsv`: the name, license, authors and references of the atlas.

CBIG distributes the volumetric parcellations in FSL's MNI152 space (MNI152NLin6Asym): the README of
its MNI parcellations says that "`FSLMNI152_1mm` and `FSLMNI152_2mm` contain parcellations which are
aligned with 2mm and 1mm MNI templates coming FSL." TemplateFlow added the 32 images to this
template on 2019-05-12 (commit 67528aa, "Add Harvard-Oxford and Schaefer2018 in
MNI152NLin2009cAsym"), with the Harvard-Oxford images and the transform
`tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5`, which TemplateFlow 2.0 keeps, and
the 16 tables on 2019-05-28 (commit 6e2eb1c), the same files as those of MNI152NLin6Asym. They came
from CBIG's files of commit 698c6e3 (2019-05-07). No record of the commands that made the images has
been found. The transform is an ITK composite transform (written by ITK 4.11.0): an affine transform
and a displacement field on the 1 mm grid of this template. As ANTs applies it, it maps points of
this template to points of MNI152NLin6Asym, so it resamples images of MNI152NLin6Asym onto this
template. How it was computed is not recorded either (templateflow/tpl-MNI152NLin2009cAsym#18 asks
for it).

The images can be reproduced from CBIG's 1 mm images
(`Schaefer2018_<N>Parcels_<K>Networks_order_FSLMNI152_1mm.nii.gz`). Resampling them onto each grid
of this template with ANTs' `antsApplyTransforms`, this transform and `MultiLabel` interpolation
gives images with the same parcels as TemplateFlow's, differing in 0 to 3 voxels of each image.
CBIG's 2 mm images, resampled onto res-2 instead, leave 10,900 to 20,337 voxels different. Most
likely, then, TemplateFlow made both resolutions from CBIG's 1 mm images with this transform and
`MultiLabel` interpolation, as it did for the Harvard-Oxford atlases. Between each image and the
MNI152NLin6Asym image of the same name, the centre of mass of a parcel moves by a median of
1.5 to 1.7 mm and by at most 2.6 to 4.2 mm, in the millimetre coordinates of each template.

In September 2019, CBIG's release v0.14.3 corrected the names of parcels: "some of the Schaefer
parcels have the wrong label names, although the parcel boundaries are correct"
(`Update_20190916_README.md`). CBIG's later files also renumber the parcels of the 17-network
parcellations of 500, 600, 800 and 1000 parcels. In December 2026, with the data fixes of
TemplateFlow 2.0 (`scripts/update_schaefer2018.py`), TemplateFlow brought this template's files to
CBIG's commit 634f676 (2026-10-01). The 16 tables were written again from CBIG's colour tables of
that commit, with the corrected names; for example, the 17-network tables now name `LimbicA` and
`LimbicB` networks (13 and 11 parcels in the 400-parcel table) where they had 24 `Limbic` parcels.
In the eight 17-network images of 500, 600, 800 and 1000 parcels (res-1 and res-2), the voxels take
CBIG's current numbers, a one-to-one renumbering of the same parcels: no voxel changes parcel, and
the header and grid stay as they were. The other 24 images are the same in both CBIG versions. The
issues about the old names (templateflow/templateflow#119, templateflow/templateflow#172 and
templateflow/tpl-MNI152NLin2009cAsym#14) concern the files before this update. After it, the 16
tables are CBIG's colour tables, and the 32 images match the resampling of CBIG's 1 mm images of
634f676 described above.

CBIG also distributes parcellations into 700 and 900 parcels, the Kong2022 17-network version, its 2
mm images, colour tables for FSLeyes and the parcels' centroid coordinates in FSL's MNI152 space,
which TemplateFlow does not hold in this template.

## License

MIT (`MIT`). The text is this template's own `docs/licenses/MIT.txt`: CBIG's `LICENSE.md`
(https://github.com/ThomasYeoLab/CBIG/blob/634f676630929a71297852d01dd92a287103e861/LICENSE.md),
with its copyright notice, "Copyright (c) 2016 Computational Brain Imaging Group (CBIG)", which the
license asks to include "in all copies or substantial portions of the Software". CBIG's README
(https://github.com/ThomasYeoLab/CBIG/blob/634f676630929a71297852d01dd92a287103e861/README.md)
points to it: "See our LICENSE file for license rights and limitations (MIT)." The license covers
CBIG's whole repository and is written for software; CBIG says nothing about the data.

## References

- Schaefer A, Kong R, Gordon EM, Laumann TO, Zuo XN, Holmes AJ, Eickhoff SB, Yeo BTT (2018).
  Local-global parcellation of the human cerebral cortex from intrinsic functional connectivity MRI.
  Cereb Cortex 28(9):3095-3114. https://doi.org/10.1093/cercor/bhx179
- Yeo BTT, Krienen FM, Sepulcre J, Sabuncu MR, Lashkari D, Hollinshead M, Roffman JL, Smoller JW,
  Zöllei L, Polimeni JR, Fischl B, Liu H, Buckner RL (2011). The organization of the human cerebral
  cortex estimated by intrinsic functional connectivity. J Neurophysiol 106(3):1125-1165.
  https://doi.org/10.1152/jn.00338.2011
