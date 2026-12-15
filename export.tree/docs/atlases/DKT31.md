# DKT31: Mindboggle's DKT31 labels of the OASIS-TRT-20 joint fusion atlas

DKT31 holds the labels of Mindboggle's OASIS-TRT-20 joint fusion atlas: the 31 cortical regions per
hemisphere of the Desikan-Killiany-Tourville (DKT) protocol (Klein & Tourville, 2012) and
Mindboggle's non-cortical labels, 96 labels in all. Mindboggle distributes the atlas in FSL's MNI152
space and in OASIS-30 space; this copy, which the fMRIPrep team made in 2018, places it on the 2 mm
grid of this template.

## Methods

Klein and Tourville (2012) labelled the T1-weighted MRI of 101 healthy participants (Mindboggle-101)
following a new protocol, the DKT protocol, which "has 31 cortical regions per hemisphere, one less
than the DK protocol" (Desikan-Killiany). FreeSurfer reconstructed the cortical surfaces (version
5.0.0 for the OASIS-TRT-20 participants) and assigned initial labels: with its Desikan-Killiany
atlas for 54 of the brains, the OASIS-TRT-20 among them, and for the other 47 with a new atlas
trained on the first 40 brains labelled. A rater at Neuromorphometrics, Inc. then edited the labels
by hand on the surfaces, "under the supervision of JT to ensure adherence to the DKT protocol".
OASIS-TRT-20 is one of the groups of Mindboggle-101: the 20 participants, aged 19 to 34 years, of
the test-retest ("reliability") sample of the Open Access Series of Imaging Studies.

Klein et al. (2017) add that "20 individuals also include CMA non-cortical labels"; most likely
these are the OASIS-TRT-20 participants, after whom the atlas is named and whose file names carry
`DKT31_CMA_labels`. The labelled brains "were used to construct multiple templates [62] and atlases
[63], including the joint fusion [64] volume atlas used by the Mindboggle software for volume-based
segmentation and labeling", where reference 64 is the joint label fusion of Wang and Yushkevich
(2013). Mindboggle's data page lists the "OASIS-TRT-20 joint fusion atlas, used internally by
Mindboggle for volume labeling". No source says how the atlas was built from the 20 brains or
brought into MNI152 space.

## Files

- `atlas-DKT31_res-2_dseg.nii.gz`: the 96 labels on the 2 mm grid of the template (97 x 115 x 97),
  118,122 labelled voxels. Labels 5 (Left-Inf-Lat-Vent) and 30 (Left-vessel) hold one voxel each, as
  upstream. Before TemplateFlow 2.0 the file was named `res-02_desc-DKT31_dseg.nii.gz`. It was
  stored as float64 until December 2026 and as int16 since, with the same labels; its qform and
  sform codes, 2 and 1 (aligned and scanner) in TemplateFlow's file (the fMRIPrep team's copy),
  became 4 (MNI152) then, as in most of the template's images.
- `atlas-DKT31_dseg.tsv`: one row per label (96), with the columns `index`, `name` and `color`, new
  in TemplateFlow 2.0. Names and colours come from FreeSurfer 7.4.1's `FreeSurferColorLUT.txt`
  (sha256 a9c498ee1071b5f7f83e9b4a53e814d71aed767e2d97576e611572e5d1083815). Labels 91 and 92 ("left
  basal forebrain", "right basal forebrain") and 630 to 632 ("cerebellar vermal lobules I-V",
  "VI-VII" and "VIII-X"), which that table does not have, are named as the comments of Mindboggle's
  `mindboggle/mio/labels.py` name them
  (https://github.com/nipy/mindboggle/blob/bc10812979d42e94b8a01ad8f98b4ceae33169e5/mindboggle/mio/labels.py),
  with no colour (`n/a`). The image holds exactly the 96 values of the table.
- `atlas-DKT31_description.json` and the row `atlas-DKT31` of `tpl-MNI152NLin2009cAsym_atlases.tsv`:
  the name, license, authors and references of the atlas.

Mindboggle shares the atlas in its OSF project Mindboggle101_atlases (https://osf.io/kgdey/). The
upstream file is `OASIS-TRT-20_jointfusion_DKT31_CMA_labels_in_MNI152_2mm_v2.nii.gz` (OSF file
5783c4069ad5a101f76b55e2, 2016-07-11, sha256
8eb901652d83905dd9015cc475cc881e0bda65c4b031857c4ca328bb0423205c), whose grid is that of FSL's
`MNI152_T1_2mm` image (MNI152NLin6Asym). In nipreps/fmriprep#794 (February 2018), the fMRIPrep team
proposed to register the two templates and resample the labels, to use them for fMRIPrep's CIFTI
outputs. The result was posted in the team's OSF project (https://osf.io/fvuh8/), first as
`oasis_trt20_DKT31-MNI152NLin.tar.gz` (2018-02-27; nipreps/niworkflows#228), with the label image
and an affine transform `transform.mat`, then as `tpl-OASISTRT20.tar.gz` (2018-06-05;
nipreps/fmriprep#1159). TemplateFlow added the label image to this template on 2019-01-16 (commit
dd8f7f7), with the same bytes as both OSF copies.

The image can be reproduced: resampling Mindboggle's 2 mm file onto this grid with ANTs'
`antsApplyTransforms`, nearest-neighbour interpolation and the affine transform gives TemplateFlow's
image exactly (0 of 1,082,035 voxels differ). The inverse transform, Mindboggle's 1 mm file or the
atlas in OASIS-30 space do not reproduce it. The transform is a 12-parameter ITK affine (scales of
about 0.98); most likely it comes from a registration between the 2 mm images of this template and
of FSL's MNI152 template, as nipreps/fmriprep#794 proposed, but the tool and settings are not
recorded. TemplateFlow held it as `tpl-MNI152NLin2009cAsym_from-OASISTRT20_mode-image_xfm.mat` until
2.0, which removes it: it points to a template that the Archive does not hold, and no file of the
Archive could use it. The same affine remains in both OSF tarballs (`transform.mat` and
`tpl-OASISTRT20_space-MNI152NLin2009cAsym_variant-2mm_transform.mat`).

Mindboggle also distributes the labels at 1 mm in MNI152 space, the labels in OASIS-30 space and the
label probabilities in both spaces, which TemplateFlow does not hold.

## License

CC BY 4.0 (`CC-BY-4.0`; text at `tf::docs/licenses/CC-BY-4.0.txt`), the license of Mindboggle's OSF
project (https://osf.io/kgdey/: `"name":"CC-By Attribution 4.0 International"`). Mindboggle's data
page (https://mindboggle.info/data.html) says: "Except where noted, all data are licensed under a
Creative Commons License", with no version in its words; the link on "Creative Commons License"
points to CC BY 4.0. The fMRIPrep team's OSF project, where this copy was first posted, states no
license. Klein and Tourville (2012) wrote that the Mindboggle-101 data, from which this atlas was
made, were available under "a Creative Commons (attribution-non-commercial-sharealike 3.0) license";
TemplateFlow follows the current statement of Mindboggle's OSF project.

## References

- Klein A, Tourville J (2012). 101 labeled brain images and a consistent human cortical labeling
  protocol. Front Neurosci 6:171. https://doi.org/10.3389/fnins.2012.00171
- Klein A, Ghosh SS, Bao FS, Giard J, Häme Y, Stavsky E, Lee N, Rossa B, Reuter M, Chaibub Neto E,
  Keshavan A (2017). Mindboggling morphometry of human brains. PLoS Comput Biol 13(2):e1005350.
  https://doi.org/10.1371/journal.pcbi.1005350
- Wang H, Yushkevich PA (2013). Multi-atlas segmentation with joint label fusion and corrective
  learning: an open source implementation. Front Neuroinform 7:27.
  https://doi.org/10.3389/fninf.2013.00027
