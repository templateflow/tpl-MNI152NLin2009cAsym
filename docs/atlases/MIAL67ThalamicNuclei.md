# MIAL67ThalamicNuclei: a probabilistic atlas of the thalamic nuclei

MIAL67ThalamicNuclei is the probabilistic atlas of the thalamic nuclei of Najdenovska et al. (2018):
14 nuclei or groups of nuclei, seven per hemisphere, delineated by clustering the diffusion MRI of
the thalamus of 67 healthy adults of the Human Connectome Project. It comes as 14 probability maps
and as a maximum-likelihood label image. The authors distribute it in their Zenodo record
(https://doi.org/10.5281/zenodo.1241074), in the space of the ICBM 2009a Nonlinear Symmetric
template; TemplateFlow holds it on the 1 mm grid of this template.

## Methods

The authors selected 70 unrelated healthy participants of the Human Connectome Project ("age range
22-36 years, 39 females"), scanned on the same 3 T Siemens Skyra, with T1-weighted, T2-weighted and
multi-shell diffusion MRI (1.25 mm voxels; b = 1000, 2000 and 3000 s/mm²). In each participant, they
took the thalamus of the FreeSurfer subcortical segmentation and removed the voxels with a
probability of CSF above 5% or a fractional anisotropy above 0.55, which are more likely internal
capsule. They computed orientation distribution functions (ODFs) with q-ball imaging (constant solid
angle; FSL's `qboot`), represented in spherical harmonics up to order 6 (28 coefficients). A
modified k-means algorithm split each thalamus into seven clusters, from the position of each voxel
and its ODF coefficients, weighted equally, with the ODF coefficients scaled by 100 and the
centroids initialized as "the average of 5000 randomly initialized k-means using only the position
as the input feature". The clusters were labelled after the anatomical subparts they represent:
"anterior group (A), ventral anterior group (VA), medio-dorsal group (MD), ventral latero-ventral
group (VLV),ventral latero-dorsal group (VLD), pulvinar (Pu) and cluster enclosing the central
lateral, the lateral posterior and the medial pulvinar (CL-LP-PuM)". "For three out of the 70 tested
cases, we observed a clustering outcome differing from the expected segmentation pattern, therefore
they were not considered for the construction of the atlas", which leaves 67.

The authors built a T1-weighted and T2-weighted template of the participants with ANTs' symmetric
diffeomorphic normalization (SyN; six iterations) and registered it nonlinearly to "the nonlinear
version of the ICBM152 atlas". They brought each participant's clusters to that space by nearest
neighbour and averaged them: the probability of a nucleus at a voxel is the proportion of
participants assigned to it there. The maximum-likelihood label of a voxel is the nucleus with the
largest probability, with ties broken at random.

## Evaluation

On 34 other healthy participants, aged 20 to 70 years and scanned on a 3 T Siemens Trio, the authors
compared the nuclei that the atlas gives in each participant's space with those of the clustering of
their own diffusion MRI. The Dice overlap was "0.6 on average, where the maximum was found for the
pulvinar left (0.74) and the minimum for the Cl-LP-PuM right (0.46)", and the volumes differed by
about 20% ("only 20% of size-mismatch"). A visual comparison with the histological atlas of Morel
"demonstrated similarity between the obtained segmentation pattern and the thalamic anatomy
presented in Morel's atlas".

## Files

- `atlas-MIAL67ThalamicNuclei_res-1_probseg.nii.gz`: the 14 probability maps (float32, 193 x 229 x
  193 x 14), in the order of the label table. The values are multiples of 1/67, from 0 to 1 (68
  distinct values).
- `atlas-MIAL67ThalamicNuclei_res-1_dseg.nii.gz`: the maximum-likelihood labels, 1 to 14, on the
  same grid, with 24,479 labelled voxels. Wherever the label is k, probability map k is the largest;
  5,776 voxels have some probability but no label, in the authors' image as well. The image was
  stored as uint8 until December 2026 and as int16 since, with the same labels.
- `atlas-MIAL67ThalamicNuclei_dseg.tsv` and `atlas-MIAL67ThalamicNuclei_probseg.tsv`: one row per
  nucleus, with the columns `index`, `name` and `color`. The probseg table is new in TemplateFlow
  2.0 and repeats the rows of the dseg table, whose order the probability maps follow.
- `atlas-MIAL67ThalamicNuclei_dseg.json`: the description of the atlas. In TemplateFlow 2.0 its
  name, license, authors, curators and references move to
  `atlas-MIAL67ThalamicNuclei_description.json` and to the row `atlas-MIAL67ThalamicNuclei` of
  `tpl-MNI152NLin2009cAsym_atlases.tsv`.

Before TemplateFlow 2.0 the images were named `res-01_atlas-MIAL67ThalamicNuclei_{dseg,probseg}`.
TemplateFlow added them on 2024-03-26 (templateflow/tpl-MNI152NLin2009cAsym#16, in a commit titled
"add NIfTI files after curation"). They come from the Zenodo record (version 1.0, published
2018-05-04): `Thalamus_Nuclei-HCP-4DSPAMs.nii.gz` (md5 53d7de7b2bdbde13eaeac7df489c2a90) and
`Thalamus_Nuclei-HCP-MaxProb.nii.gz` (md5 99319a36e5766fbfa5c927543af98d77). The record's images
have 197 x 233 x 189 voxels of 1 mm from (-98, -134, -72) mm; this template's 1 mm grid has 193 x
229 x 193 voxels from (-96, -132, -78) mm. TemplateFlow's images keep the record's millimetre
coordinates, taking those of ICBM 2009a Nonlinear Symmetric as this template's, with no registration
between the two: voxel (i, j, k) of TemplateFlow's images is voxel (i + 2, j + 2, k - 6) of the
record's, and the rest of the grid is 0. The label image equals the record's (0 voxels differ). In
December 2026, with the data fixes of TemplateFlow 2.0 (`scripts/restore_mial67_probseg.py`), the
probability maps were copied again from the record by this offset, with no interpolation, and now
equal the record's maps (0 voxels differ; no nonzero voxel of the record falls outside the grid).
The previous copy held tiny values (2e-16 to 6e-15) in 72 to 212 voxels of each of maps 8 to 14,
where the record holds 0.

The colours of the table are those of the record's `Thalamic_Nuclei-ColorLUT.txt`; the names are
not:

| Labels | Zenodo record | TemplateFlow |
|---|---|---|
| 1, 8 | LH-Pulvinar | thal-lh-pulvinar |
| 2, 9 | LH-Anterior | thal-lh-ventral-anterior |
| 3, 10 | LH-Medio_Dorsal | thal-lh-mediodorsal |
| 4, 11 | LH-Ventral_Latero_Dorsal | thal-lh-lateral-posterior-ventral-posterior-group |
| 5, 12 | LH-Central_Lateral-Lateral_Posterior-Medial_Pulvinar | thal-lh-pulvinar-medial-centrolateral-group |
| 6, 13 | LH-Ventral_Anterior | thal-lh-ventrolateral |
| 7, 14 | LH-Ventral_Latero_Ventral | thal-lh-ventral-posterior-ventrolateral-group |

Labels 8 to 14 are the right-hemisphere nuclei (`RH-` and `thal-rh-`). Labels 1 and 3 name the same
groups in other words, and label 5 names the medial pulvinar and the central lateral nucleus but not
the lateral posterior one. Labels 2, 4, 6 and 7 are named differently: TemplateFlow's label 2 is
"ventral-anterior", where the record's label 2 is "Anterior" and its "Ventral_Anterior" is label 6.
TemplateFlow's names, without the `hemi` column, are also those of `config/Thalamus.tsv` in the
GitHub repository yasseraleman/mialthalnucparc
(https://github.com/yasseraleman/mialthalnucparc/blob/2da9c06261b32504e268957607539d1410708d6a/config/Thalamus.tsv),
a file first committed on 2024-05-31, after TemplateFlow's table. Y. Alemán-Gómez, an author of the
atlas, is one of its curators in TemplateFlow. No source explains the mapping from the record's
names.

The record also holds the pseudocode of the template construction, the list of HCP participants and
a supplementary figure, which TemplateFlow does not hold.

## License

CC BY-SA 4.0 (`CC-BY-SA-4.0`; text at `tf::docs/licenses/CC-BY-SA-4.0.txt`), the license of the
Zenodo record (https://doi.org/10.5281/zenodo.1241074: `"license": {"id": "cc-by-sa-4.0"}` in its
metadata). The record's README says otherwise: "Copyright (c) - All rights reserved. University of
Lausanne. 2018." The article is licensed under CC BY 4.0, and TemplateFlow's sidecar said
`"License": "CC-BY-4"` until TemplateFlow 2.0. TemplateFlow's images are the record's images on
another grid, so the ShareAlike terms apply to them.

## References

- Najdenovska E, Alemán-Gómez Y, Battistella G, Descoteaux M, Hagmann P, Jacquemont S, Maeder P,
  Thiran JP, Fornari E, Bach Cuadra M (2018). In-vivo probabilistic atlas of human thalamic nuclei
  based on diffusion-weighted magnetic resonance imaging. Sci Data 5(1):180270.
  https://doi.org/10.1038/sdata.2018.270
- Najdenovska E, Alemán-Gómez Y, Bach Cuadra M (2018). Dataset In-vivo probabilistic atlas of human
  thalamic nuclei based on diffusion weighted magnetic resonance imaging (version 1.0). Zenodo.
  Dataset. https://doi.org/10.5281/zenodo.1241074
