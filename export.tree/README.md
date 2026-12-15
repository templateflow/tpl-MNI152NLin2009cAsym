# ICBM 152 Nonlinear Asymmetric template, version 2009c

An unbiased average of the T1-weighted, T2-weighted and PD-weighted MRI scans of 152 young adults
from the International Consortium for Brain Mapping (ICBM), built at the Montreal Neurological
Institute (MNI) by Fonov et al. (2009, 2011).
It is one of six ICBM 2009 nonlinear templates that the MNI distributes
(https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/).
All six describe the same anatomy and differ in sampling and preprocessing:
the 2009c versions were corrected for intensity non-uniformity with N3 version 1.11,
and their sampling differs from the 2009a versions.
This template is asymmetric: it keeps the average differences between the left and right
hemispheres. Fonov et al. (2011) recommend asymmetric templates as registration targets for
studies whose main goal is not to compare the two sides.
Besides the MNI's images, TemplateFlow holds 2 mm versions of them, files made for fMRIPrep and
related tools, FreeSurfer segmentations of the template, eight atlases and a transform from
MNI152NLin6Asym.

## Participants

152 healthy young adults (86 men, 66 women), aged 18 to 44 years (mean 25.0, SD 4.9),
scanned on a Philips 1.5 T Gyroscan at the MNI as part of the ICBM project
(Mazziotta et al., 1995). These are the subjects of the linear ICBM152 template.

- T1w: spoiled gradient echo, sagittal, 140 contiguous 1 mm slices,
  TR 18 ms, TE 10 ms, flip angle 30°.
- PDw and T2w: dual-contrast fast spin echo, axial, TR 3300 ms, TE 34 ms and 120 ms,
  2 mm slices.

## Methods

Each scan was corrected for intensity non-uniformity (N3; Sled et al., 1998),
its intensities scaled linearly to the range of the ICBM152 template,
registered linearly (nine parameters) to the ICBM152 stereotaxic space with `mritotal`
(Collins et al., 1994), and brain-masked with BET (Smith, 2002).

The T1w average was then built iteratively, starting from the linear ICBM152 template:
at each iteration, every scan was registered nonlinearly to the current average with ANIMAL
(Collins et al., 1995), and a new average was computed from the registered scans,
with registrations at finer scales as the iterations went on (20 iterations until convergence).

The T2w, PDw and tissue probability maps were averaged with the deformations estimated on the
T1w scans. The tissue probability maps (CSF, GM, WM) come from a genetic tissue classification
of each T1w scan (Tohka et al., 2007), followed by a partial volume estimation that used the three
contrasts (Tohka et al., 2004). The MNI also distributes a brain mask, an eye mask and a face mask
of the template.

The histories recorded in the MNI's MINC files show the six averages computed on 2009-07-30 from
the same 152 subject images, and the brain and eye masks resampled onto this template's grid the
same day from masks made earlier (the eye mask for the 2009a asymmetric template). The face mask is
that of the MNI's 6th generation symmetric model (2006).

## Files

The 1 mm images (`res-1`) come from the MNI's NIfTI distribution
(`mni_icbm152_nlin_asym_09c_nifti.zip`), and the 2 mm images (`res-2`) were made from them;
TemplateFlow took both in October 2018 from NiWorkflows' package
`tpl-MNI152NLin2009cAsym-1.0.0.tar.gz` (released 2018-05-29). They are in RAS orientation, with
their coordinates labelled as MNI152 space (NIfTI sform and qform codes 4), and each 2 mm voxel
centre is the centre of a block of 2 x 2 x 2 voxels of the 1 mm lattice.

The T1w, T2w and PD averages are not on the MNI's scale (about 0 to 100): their values x are
rescaled linearly to 0 to 10000, as 1e4 (x - min) / (max - min). Since December 2026, they are
stored as int16 with a scaling slope of each image's maximum over 32767 (`scl_slope` 10000 / 32767
at 1 mm, `scl_inter` 0; `scripts/rebuild_anatomicals.py`), so that the 1 mm images read as that
scale within 0.153 (half a storage step); the 2 mm images interpolate the MNI's values at each 2 mm
voxel centre with a cubic B-spline (order 3, mirror boundary), on the same scale, with values below
0 set to 0 (the spline exceeds 10000 in two voxels of the T2w and one of the PD, up to 10118.5). The
earlier copies held the 1 mm values rounded to whole numbers, and 2 mm images resampled trilinearly
from the 1 mm values. `desc-brain_T1w` is the T1w with the voxels outside `desc-brain_mask` set to
0, at each resolution.

The 1 mm tissue probability maps and masks hold the MNI's values (the probability maps at float32
precision). The 2 mm probability maps are means of the 2 x 2 x 2 blocks of the 1 mm maps, and the 2
mm masks take the value of one 1 mm voxel of each block; FreeSurfer's `mri_convert -vs 2 2 2`
reproduces both exactly, with trilinear and nearest-neighbour interpolation.

In December 2026, the label images that were not stored as TemplateFlow 2.0 stores labels (int16
for segmentations, uint8 for masks, no scaling) were written again in that form, with the same
labels (`scripts/set_storage.py`). Two of them misled readers that truncate values: the 2 mm carpet
segmentation read every label k as slightly less than k, so truncation gave k - 1, and the
background of the 2 mm face mask read as -1.07e-14, so `astype(bool)` turned the whole image on.

| Files | Content |
|---|---|
| `res-1` `T1w`, `T2w`, `PD` | The averages at 1 mm (193 x 229 x 193 voxels), on the 0 to 10000 scale |
| `res-2` `T1w`, `T2w`, `PD` | The averages at 2 mm (97 x 115 x 97 voxels), on the same scale |
| `res-{1,2}` `label-{CSF,GM,WM}_probseg` | Tissue probability maps |
| `res-{1,2}` `desc-brain_mask`, `desc-eye_mask`, `desc-face_mask` | The MNI's brain, eye and face masks |
| `res-{1,2}` `desc-brain_T1w` | The T1w inside the brain mask |
| `res-1` `label-brain_probseg` | A soft brain mask (below) |
| `res-1` `desc-BrainCerebellumExtraction_mask`, `desc-BrainCerebellumRegistration_mask` | The brain mask grown by about 15.5 mm and 8.5 mm (below) |
| `res-{1,2}` `desc-carpet_dseg` | Harvard-Oxford labels grouped for fMRIPrep's carpet plots (below) |
| `res-2` `boldref` | fMRIPrep's BOLD reference template (below) |
| `seg-{aparcaseg,brainstem,gtm,hippocampusAmygdala,thalamicNuclei,wmparc}` `res-1` `dseg` | FreeSurfer 7.4.1 segmentations of the 1 mm T1w (below) |
| `seg-aseg` `res-{1,2,3,4}` `dseg`, `probseg` | FreeSurfer's aseg labels, of unrecorded provenance (below) |
| `from-MNI152NLin6Asym_mode-image_xfm.h5` | The transform from MNI152NLin6Asym (below) |
| `atlas-*` | Eight atlases (below) |

`res-1` `label-brain_probseg` (2020) is the 1 mm brain mask dilated twice by one voxel, with 1 in
the first dilation and 0.95 in the second ring, smoothed by a Gaussian of 1 voxel
(`scripts/softbrainmask.py`, which reproduces it exactly); NiWorkflows maps it into each BOLD run as
a first brain mask. Its copy `res-01_desc-brain_probseg` is merged into it in TemplateFlow 2.0.

The two BrainCerebellum masks (2019) hold the voxels within about 15.5 mm (`Extraction`) and 8.5 mm
(`Registration`) of the 1 mm brain mask; no record says how they were made. NiWorkflows' brain
extraction uses the `Extraction` mask as its registration mask.

`desc-carpet_dseg` groups the labels of FSL's Harvard-Oxford atlases (the maximum-probability images
of the lateralized cortical atlas at 0% and of the subcortical atlas at 25%) for the carpet plots of
fMRIPrep: 1 to 5 for white matter, the lateral ventricles and the brainstem, 34 to 51 for 14
subcortical structures, 101 to 196 for 96 cortical areas, and 255 for the rest of the brain mask
("Cerebellum and Midbrain"). NiWorkflows made it in 2016 (`scripts/parcellation.py` of its package)
by copying Harvard-Oxford's MNI152NLin6Asym labels onto this grid by their world coordinates, with
no registration between the two templates: where the templates differ, the labels follow
MNI152NLin6Asym, and 18,710 of the 1,850,397 labelled 1 mm voxels lie outside this template's brain
mask. Its table (`desc-carpet_dseg.tsv`, 117 rows) gives the name of each label and, in `xyz`, its
centre of mass in voxel indices of the 2 mm grid.

`res-2_boldref` (`res-02_desc-fMRIPrep_boldref` until TemplateFlow 2.0) was made from 824 BOLD
reference images in this space, computed by fMRIPrep 1.2.0-dev0 for 4 subjects of each of 52
OpenNeuro datasets, which fMRIPrep's package `tpl-fMRIPrep-1.0.1` (2018) lists. That package's
`scripts/template.py` gives the recipe (each image minus its median outside the brain mask, divided
by its 80th percentile inside it, then the voxelwise median of all), but as stored it does not run.
NiWorkflows registers the image to the BOLD reference of each run (an affine registration) to bring
`label-brain_probseg` into that run. In December 2026, its display range (`cal_min`, `cal_max`) was
set to its values, 0 to 1351.6.

The six `seg-*` segmentations other than `seg-aseg` (2026-11-30) are FreeSurfer 7.4.1 segmentations
of the 1 mm T1w itself, exported from PETPrep 0.0.10: they are not population atlases of these
structures. Their sidecars name the FreeSurfer models and keep `ReferenceImageSHA256`, the SHA-256
of the T1w they were computed from, which held the same 0 to 10000 values rounded to whole numbers.

The `seg-aseg` segmentations (2025-05-02) give labels of FreeSurfer's aseg (43 structures and the
background), as label images and as probability images whose 44 volumes sum to 1 in each voxel, at
1, 2, 3 (65 x 77 x 65 voxels) and 4 mm (49 x 58 x 49 voxels). No record says how they were made or
under which terms (templateflow/tpl-MNI152NLin2009cAsym#23). The coarser images are not resampled
from the 1 mm ones, and these labels are not those of the 2026 `seg-aparcaseg` (left cerebral
cortex: 415,501 voxels against 309,199).

`from-MNI152NLin6Asym_mode-image_xfm.h5` (2019-05-12) is an ANTs composite transform (an affine and
a displacement field on the `res-1` grid) that maps images of MNI152NLin6Asym onto this template;
TemplateFlow made this template's Harvard-Oxford and Schaefer2018 images with it. Resampled onto
this template's 1 mm grid with it, the 1 mm T1w of MNI152NLin6Asym correlates with this template's
T1w at r = 0.896 inside the brain mask, against 0.800 with no transform. No record gives the
registration that produced it (templateflow/tpl-MNI152NLin2009cAsym#18), and no file of TemplateFlow
maps this template onto MNI152NLin6Asym.

TemplateFlow 2.0 removes four files (their old names keep serving their last content):
`from-OASISTRT20_mode-image_xfm.mat`, the affine with which the fMRIPrep team moved DKT31 from FSL's
MNI152 space onto this template (its name is the atlas's, not that of a template TemplateFlow
holds); the two head masks `res-01_desc-head_mask` and `res-02_desc-head_mask`, which are the head
mask of MNI152Lin on a larger grid, with every voxel at and below z = 0 mm set to 1, not a head mask
of this template; and `res-02_atlas-HOSPA_probseg`, whose voxels are all 0
(templateflow/tpl-MNI152NLin2009cAsym#9).

`CHANGES` gives the details of the data changes of December 2026, among them the
MIAL67ThalamicNuclei probabilities copied again from the authors' record, Schaefer2018 updated to
CBIG's current files, and the centres of mass and ten names of the carpet table corrected.

## Atlases

Each atlas has a page in `docs/atlases/`. The atlases that other templates hold too have a shared
description in the TemplateFlow Archive, which their page points to: `tf::docs/atlases/HOCPA.md`,
`tf::docs/atlases/HOCPAL.md`, `tf::docs/atlases/HOSPA.md` and `tf::docs/atlases/Schaefer2018.md`.

| Atlas | Content | Files | Page |
|---|---|---|---|
| DKT31 | Mindboggle's labels of the OASIS-TRT-20 joint fusion atlas: 31 cortical regions per hemisphere (Desikan-Killiany-Tourville protocol) and non-cortical labels, 96 in all (Klein & Tourville, 2012) | `res-2` | [docs/atlases/DKT31.md](docs/atlases/DKT31.md) |
| DiFuMo | Dictionaries of 64 to 1024 functional modes (Dadi et al., 2020) | `scale-{64,128,256,512,1024}`, `res-{5,6}` | [docs/atlases/DiFuMo.md](docs/atlases/DiFuMo.md) |
| HOCPA | Harvard-Oxford cortical atlas, 48 areas (Makris et al., 2006) | `seg-{th0,th25,th50}`, `res-{1,2}` | [docs/atlases/HOCPA.md](docs/atlases/HOCPA.md) |
| HOCPAL | Harvard-Oxford cortical atlas, left and right labelled apart, 96 areas | as HOCPA | [docs/atlases/HOCPAL.md](docs/atlases/HOCPAL.md) |
| HOSPA | Harvard-Oxford subcortical atlas, 21 structures | as HOCPA | [docs/atlases/HOSPA.md](docs/atlases/HOSPA.md) |
| MASSP20 | The parcellation of the MASSP 2.0 Younger atlas: 35 subcortical structures in 63 labels, from 50 participants aged 18 to 40 years (Bazin et al., 2025) | `res-1` | [docs/atlases/MASSP20.md](docs/atlases/MASSP20.md) |
| MIAL67ThalamicNuclei | 14 thalamic nuclei or groups of nuclei, seven per hemisphere, from the diffusion MRI of 67 adults, as probabilities and labels (Najdenovska et al., 2018) | `res-1` | [docs/atlases/MIAL67ThalamicNuclei.md](docs/atlases/MIAL67ThalamicNuclei.md) |
| Schaefer2018 | Cortical parcellations of 100 to 1000 parcels, matched with 7 and 17 networks (Schaefer et al., 2018) | `seg-{7n,17n}`, eight scales, `res-{1,2}` | [docs/atlases/Schaefer2018.md](docs/atlases/Schaefer2018.md) |

The Harvard-Oxford and Schaefer2018 images were moved from MNI152NLin6Asym with the transform above.
DKT31 was moved from FSL's MNI152 space with the affine that TemplateFlow 2.0 removes. DiFuMo's
images are the authors' own, on their grids: 104 x 123 x 104 voxels from (-96, -132, -78) mm, of 2
mm (`res-5`) and of 3 mm (`res-6`), which are not this template's 2 mm and 3 mm grids
(templateflow/tpl-MNI152NLin2009cAsym#19). The authors made MASSP 2.0 in the space of the MNI's
2009b template and MIAL67ThalamicNuclei in that of the 2009a symmetric template.
MIAL67ThalamicNuclei keeps the label names it has had in TemplateFlow since 2024, which the tools of
one of its authors (Yasser Aleman-Gomez) also use; eight of them differ from those of the authors'
Zenodo record, and its page compares the two.

## License

The template is distributed under the MNI's copyright notice (`LicenseRef-HPND-MNI`, in `LICENSE`).
TemplateFlow applies it to every file outside the atlases, the files made by NiWorkflows,
fMRIPrep, PETPrep and TemplateFlow included, except the carpet segmentation, which takes the license
of Harvard-Oxford (CC BY-SA 4.0), as its sidecar says. No record gives the terms of `seg-aseg`, to
which TemplateFlow applies the template's.
The atlases have their own licenses: Harvard-Oxford and MIAL67ThalamicNuclei CC BY-SA 4.0
(`tf::docs/licenses/CC-BY-SA-4.0.txt`); DKT31, DiFuMo and MASSP20 CC BY 4.0
(`tf::docs/licenses/CC-BY-4.0.txt`; DiFuMo's is TemplateFlow's assertion, as its authors state
none); Schaefer2018 MIT (`docs/licenses/MIT.txt`). Their pages quote each source.

## References

- Bazin PLEA, Alkemade A, Miletic S, Forstmann BU (2025). MASSP 2.0 Younger Probabilistic Atlas
  (version 2). University of Amsterdam / Amsterdam University of Applied Sciences. Dataset.
  https://doi.org/10.21942/uva.27291963.v2
- Collins DL, Neelin P, Peters TM, Evans AC (1994). Automatic 3D intersubject registration of MR
  volumetric data in standardized Talairach space. J Comput Assist Tomogr 18(2):192-205.
  https://doi.org/10.1097/00004728-199403000-00005
- Collins DL, Holmes CJ, Peters TM, Evans AC (1995). Automatic 3-D model-based neuroanatomical
  segmentation. Hum Brain Mapp 3(3):190-208. https://doi.org/10.1002/hbm.460030304
- Dadi K, Varoquaux G, Machlouzarides-Shalit A, Gorgolewski KJ, Wassermann D, Thirion B, Mensch A
  (2020). Fine-grain atlases of functional modes for fMRI analysis. NeuroImage 221:117126.
  https://doi.org/10.1016/j.neuroimage.2020.117126
- Fonov VS, Evans AC, McKinstry RC, Almli CR, Collins DL (2009). Unbiased nonlinear average
  age-appropriate brain templates from birth to adulthood. NeuroImage 47(S1):S102.
  https://doi.org/10.1016/S1053-8119(09)70884-5
- Fonov V, Evans AC, Botteron K, Almli CR, McKinstry RC, Collins DL (2011). Unbiased average
  age-appropriate atlases for pediatric studies. NeuroImage 54(1):313-327.
  https://doi.org/10.1016/j.neuroimage.2010.07.033
- Klein A, Tourville J (2012). 101 labeled brain images and a consistent human cortical labeling
  protocol. Front Neurosci 6:171. https://doi.org/10.3389/fnins.2012.00171
- Makris N, Goldstein JM, Kennedy D, Hodge SM, Caviness VS, Faraone SV, Tsuang MT, Seidman LJ
  (2006). Decreased volume of left and total anterior insular lobule in schizophrenia. Schizophr
  Res 83(2-3):155-171. https://doi.org/10.1016/j.schres.2005.11.020
- Mazziotta JC, Toga AW, Evans A, Fox P, Lancaster J (1995). A probabilistic atlas of the human
  brain: theory and rationale for its development. NeuroImage 2(2):89-101.
  https://doi.org/10.1006/nimg.1995.1012
- Najdenovska E, Alemán-Gómez Y, Battistella G, Descoteaux M, Hagmann P, Jacquemont S, Maeder P,
  Thiran JP, Fornari E, Bach Cuadra M (2018). In-vivo probabilistic atlas of human thalamic nuclei
  based on diffusion-weighted magnetic resonance imaging. Sci Data 5(1):180270.
  https://doi.org/10.1038/sdata.2018.270
- Schaefer A, Kong R, Gordon EM, Laumann TO, Zuo XN, Holmes AJ, Eickhoff SB, Yeo BTT (2018).
  Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI.
  Cereb Cortex 28(9):3095-3114. https://doi.org/10.1093/cercor/bhx179
- Sled JG, Zijdenbos AP, Evans AC (1998). A nonparametric method for automatic correction of
  intensity nonuniformity in MRI data. IEEE Trans Med Imaging 17(1):87-97.
  https://doi.org/10.1109/42.668698
- Smith SM (2002). Fast robust automated brain extraction. Hum Brain Mapp 17(3):143-155.
  https://doi.org/10.1002/hbm.10062
- Tohka J, Zijdenbos A, Evans A (2004). Fast and robust parameter estimation for statistical
  partial volume models in brain MRI. NeuroImage 23(1):84-97.
  https://doi.org/10.1016/j.neuroimage.2004.05.007
- Tohka J, Krestyannikov E, Dinov ID, MacKenzie-Graham A, Shattuck DW, Ruotsalainen U, Toga AW
  (2007). Genetic algorithms for finite mixture model based voxel classification in neuroimaging.
  IEEE Trans Med Imaging 26(5):696-711. https://doi.org/10.1109/TMI.2007.895453
