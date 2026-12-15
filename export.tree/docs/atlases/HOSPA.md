# HOSPA in MNI152NLin2009cAsym

The Harvard-Oxford subcortical structural atlas covers 21 structures (cerebral white matter,
cerebral cortex, lateral ventricle, thalamus, caudate, putamen, pallidum, hippocampus, amygdala and
accumbens in each hemisphere, and the brainstem), which FSL distributes as probability maps and as
maximum-probability label images (Makris et al., 2006); its global description is
`tf::docs/atlases/HOSPA.md`.

## Files

- `atlas-HOSPA_seg-th{0,25,50}_res-{1,2}_dseg.nii.gz`: FSL's maximum-probability images thresholded
  at 0, 25 and 50% (`HarvardOxford-sub-maxprob-thr{0,25,50}-1mm.nii.gz`), on the 1 mm grid (193 x
  229 x 193) and the 2 mm grid (97 x 115 x 97) of the template. Each voxel holds FSL's index of the
  structure plus 1 (1 to 21), or 0; every image holds the 21 labels. Before TemplateFlow 2.0 the
  threshold was written `desc-th0`, `desc-th25` and `desc-th50`. The images were stored as uint8
  until December 2026 and as int16 since, with the same labels.
- `atlas-HOSPA_dseg.tsv`: one row per structure, with the columns `index` and `name`, new in
  TemplateFlow 2.0. The rows come from `HarvardOxford-Subcortical.xml` of FSL's data_atlases
  repository (tag 2103.0, commit b3ad6133f7, sha256
  4aa369944d514843a07b5e6febac0c844e76fc1980ab203a0021b083de699650): `index` is FSL's index plus 1,
  the value in the images, and the names are FSL's current ones ("Left Lateral Ventricle", which FSL
  5's description spelt "Left Lateral Ventrical"). There is no row for the background, and every
  value of the images has a row. Unlike the Harvard-Oxford tables of MNI152NLin6Asym, this table has
  no `xyz` column: FSL's reference points are voxels of FSL's MNI152 images (MNI152NLin6Asym), not
  of this template, so TemplateFlow leaves them out here.
- `atlas-HOSPA_description.json` and the row `atlas-HOSPA` of `tpl-MNI152NLin2009cAsym_atlases.tsv`:
  the name, license, authors and references of the atlas.

TemplateFlow added the six images on 2019-05-12 (commit 67528aa, "Add Harvard-Oxford and
Schaefer2018 in MNI152NLin2009cAsym"), with the transform
`tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5`, which TemplateFlow 2.0 keeps. They
came with no table, and no record of the commands that made them has been found. The transform is an
ITK composite transform (written by ITK 4.11.0): an affine transform and a displacement field on the
1 mm grid of this template. As ANTs applies it, it maps points of this template to points of
MNI152NLin6Asym, so it resamples images of MNI152NLin6Asym onto this template. How it was computed
is not recorded either (templateflow/tpl-MNI152NLin2009cAsym#18 asks for it).

The images can be reproduced from the 1 mm maximum-probability images of the Harvard-Oxford archive
on NITRC (`HarvardOxford.tgz`, https://www.nitrc.org/frs/download.php/9902/HarvardOxford.tgz, sha256
43f3cf29ea8b019d15247428c9a26569045f0637d5c40d144da821a6c324cfcf, the file nilearn fetches;
MNI152NLin6Asym holds the same voxels). Resampling them onto each grid of this template with ANTs'
`antsApplyTransforms`, this transform and `MultiLabel` interpolation gives images that differ from
TemplateFlow's in 2 of the 8,530,021 voxels at res-1 and in none of the 1,082,035 voxels at res-2.
FSL's 2 mm images, resampled onto res-2 instead, leave 8,313 to 20,993 voxels different. Most
likely, then, TemplateFlow made both resolutions from FSL's 1 mm images with this transform and
`MultiLabel` interpolation; the two remaining voxels are most likely numerical differences between
ANTs builds. Between each image and the MNI152NLin6Asym image of the same name, the centre of mass
of a label moves by a median of 0.8 to 1.0 mm and by at most 1.3 mm, in the millimetre coordinates
of each template.

TemplateFlow holds no probability maps of this atlas in this template. Until TemplateFlow 2.0 it
held `tpl-MNI152NLin2009cAsym_res-02_atlas-HOSPA_probseg.nii.gz`, added in the same commit: a 3D
image whose voxels are all 0 (uint8, with a scaling slope of 0.01), not FSL's 4D probability maps
(templateflow/tpl-MNI152NLin2009cAsym#9). TemplateFlow 2.0 removes it. FSL's 21 probability maps are
in MNI152NLin6Asym, as `tpl-MNI152NLin6Asym_atlas-HOSPA_res-{1,2}_probseg.nii.gz`.

## License

CC BY-SA 4.0 (`CC-BY-SA-4.0`; text at `tf::docs/licenses/CC-BY-SA-4.0.txt`). FSL's license page
(https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html) says: "The Cerebellum and Harvard-Oxford atlases,
whilst not being the property of Oxford, are released under the CC BY-SA 4.0 licence". FSL has said
so since 2025-08-05; before, the atlases came under FSL's non-commercial licence. These images are
TemplateFlow's resampling of FSL's, so the ShareAlike terms apply to them.

## References

- Makris N, Goldstein JM, Kennedy D, Hodge SM, Caviness VS, Faraone SV, Tsuang MT, Seidman LJ
  (2006). Decreased volume of left and total anterior insular lobule in schizophrenia. Schizophr Res
  83(2-3):155-171. https://doi.org/10.1016/j.schres.2005.11.020
