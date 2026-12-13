# HOCPAL in MNI152NLin2009cAsym

The lateralized Harvard-Oxford cortical structural atlas splits each of the 48 cortical areas of the
Harvard-Oxford atlas (Makris et al., 2006) into a left and a right label (96 labels), as the
Harvard-Oxford archive on NITRC holds it; its global description is `tf::docs/atlases/HOCPAL.md`.

## Files

- `atlas-HOCPAL_seg-th{0,25,50}_res-{1,2}_dseg.nii.gz`: the archive's maximum-probability images
  thresholded at 0, 25 and 50% (`HarvardOxford-cortl-maxprob-thr{0,25,50}-1mm.nii.gz`), on the 1 mm
  grid (193 x 229 x 193) and the 2 mm grid (97 x 115 x 97) of the template. Each voxel holds FSL's
  index of the label plus 1 (1 to 96; odd values are left, even values right), or 0. The th0 and
  th25 images hold the 96 labels. The th50 images lack labels 19 and 20 (left and right Superior
  Temporal Gyrus, posterior division) and 93 and 94 (left and right Supracalcarine Cortex): FSL's
  own 1 mm thr50 image already lacks 19, 20 and 93, and label 94, 13 voxels in that image, is lost
  in the resampling. Before TemplateFlow 2.0 the threshold was written `desc-th0`, `desc-th25` and
  `desc-th50`. The images were stored as uint8 until December 2026 and as int16 since, with the same
  labels.
- `atlas-HOCPAL_dseg.tsv`: one row per label, with the columns `index` and `name`, new in
  TemplateFlow 2.0. The rows come from `HarvardOxford-Cortical-Lateralized.xml` (sha256
  c4dcb7830b9006dc2f1f62ddb29f890122b0638a7418e0f6fb736f85f678f61b) of the Harvard-Oxford archive on
  NITRC, which nilearn fetches (`HarvardOxford.tgz`,
  https://www.nitrc.org/frs/download.php/9902/HarvardOxford.tgz, sha256
  43f3cf29ea8b019d15247428c9a26569045f0637d5c40d144da821a6c324cfcf); FSL's current data_atlases
  repository has no lateralized atlas. `index` is FSL's index plus 1, the value in the images. Every
  value of the images has a row; the rows of labels 19, 20, 93 and 94 have no voxel in the th50
  images. Unlike the Harvard-Oxford tables of MNI152NLin6Asym, this table has no `xyz` column: FSL's
  reference points are voxels of FSL's MNI152 images (MNI152NLin6Asym), not of this template, so
  TemplateFlow leaves them out here.
- `atlas-HOCPAL_description.json` and the row `atlas-HOCPAL` of
  `tpl-MNI152NLin2009cAsym_atlases.tsv`: the name, license, authors and references of the atlas.

TemplateFlow added the six images on 2019-05-12 (commit 67528aa, "Add Harvard-Oxford and
Schaefer2018 in MNI152NLin2009cAsym"), with the transform
`tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5`, which TemplateFlow 2.0 keeps. They
came with no table, and no record of the commands that made them has been found. The transform is an
ITK composite transform (written by ITK 4.11.0): an affine transform and a displacement field on the
1 mm grid of this template. As ANTs applies it, it maps points of this template to points of
MNI152NLin6Asym, so it resamples images of MNI152NLin6Asym onto this template. How it was computed
is not recorded either (templateflow/tpl-MNI152NLin2009cAsym#18 asks for it).

The images can be reproduced from the 1 mm maximum-probability images in `HarvardOxford.tgz`
(MNI152NLin6Asym holds the same voxels). Resampling them onto each grid of this template with ANTs'
`antsApplyTransforms`, this transform and `MultiLabel` interpolation gives images that differ from
TemplateFlow's in 0 to 2 of the 8,530,021 voxels at res-1 and in none of the 1,082,035 voxels at
res-2. FSL's 2 mm images, resampled onto res-2 instead, leave 11,339 to 15,340 voxels different.
Most likely, then, TemplateFlow made both resolutions from FSL's 1 mm images with this transform and
`MultiLabel` interpolation; the few remaining voxels are most likely numerical differences between
ANTs builds.

Because the res-2 images come from FSL's 1 mm images, they hold the same labels as the res-1 images.
At th50 they lack labels that MNI152NLin6Asym holds: label 94 at res-1, and labels 19 and 20 at
res-2, where MNI152NLin6Asym holds FSL's 2 mm image. Between each image and the MNI152NLin6Asym
image of the same name, the centre of mass of a label moves by a median of 1.4 to 1.5 mm (in the
millimetre coordinates of each template), and by at most 3.0 mm at th0, 4.2 mm at th25 and 5.3 mm at
th50.

TemplateFlow holds no probability maps of this atlas in this template. The archive's 4D probability
maps are in MNI152NLin6Asym, as `tpl-MNI152NLin6Asym_atlas-HOCPAL_res-{1,2}_probseg.nii.gz`.

## License

CC BY-SA 4.0 (`CC-BY-SA-4.0`; text at `tf::docs/licenses/CC-BY-SA-4.0.txt`). FSL's license page
(https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html) says: "The Cerebellum and Harvard-Oxford atlases,
whilst not being the property of Oxford, are released under the CC BY-SA 4.0 licence". FSL has said
so since 2025-08-05; before, the atlases came under FSL's non-commercial licence. The lateralized
images exist only in the NITRC archive, which states no license of its own. These images are
TemplateFlow's resampling of FSL's, so the ShareAlike terms apply to them.

## References

- Makris N, Goldstein JM, Kennedy D, Hodge SM, Caviness VS, Faraone SV, Tsuang MT, Seidman LJ
  (2006). Decreased volume of left and total anterior insular lobule in schizophrenia. Schizophr Res
  83(2-3):155-171. https://doi.org/10.1016/j.schres.2005.11.020
