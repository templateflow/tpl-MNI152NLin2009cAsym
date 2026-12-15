# MASSP20: the MASSP 2.0 younger atlas of subcortical structures

MASSP20 is the parcellation of the MASSP 2.0 Younger Probabilistic Atlas of Bazin, Alkemade, Miletic
and Forstmann (https://doi.org/10.21942/uva.27291963.v2): 35 subcortical structures, in 63 labels
(most structures have a left and a right label), from the 50 participants aged 18 to 40 years of the
high-resolution sample of the AHEAD database. The authors made it in the MNI2009b space;
TemplateFlow holds it on the 1 mm grid of this template.

## Methods

No publication describing MASSP 2.0 has been found, and its records cite none. Its records on the
University of Amsterdam figshare describe the maps. The Younger record reads: "Probabilistic maps
for 35 subcortical structures from the younger section of the high-resolution sample of the AHEAD
database (18 to 40 year old, 50 subjects). A parcellation as well as average and standard deviation
maps for each individual structure are provided, all in MNI2009b space (note that the voxel data is
stored in RPS, not RAS)." Three other records hold the same maps for the whole sample (Lifespan:
18 to 80 years, 97 subjects) and for its middle-aged (41 to 60 years, 24 subjects) and older
(61 to 80 years, 23 subjects) sections. A fifth record holds the "Computational priors for 35
subcortical structures derived from the AHEAD database, to be used in the MASSP algorithm".

MASSP, the multi-contrast anatomical subcortical structures parcellation (Bazin et al., 2020),
parcellates the subcortex of individuals from quantitative 7 T MRI: the R1, R2* and QSM maps of the
MP2RAGEME sequence. As published, it parcellated 17 structures (31 with the left and right sides
apart) with priors built from manual delineations of 10 participants ("average age 24.4, eight
female"), each "co-registered to a MP2RAGEME anatomical template built from 105 subjects co-aligned
with the MNI2009b atlas" with the SyN algorithm of ANTs. The priors of MASSP 2.0 support "R1,
R2star, QSM and PD ratio derived from MP2RAGEME (or MP2RAGE+ME-GRE) data at 7T, and R1, R2star,
MTsat, QSM, PD derived from MPM at 3T and 7T" (Parcellation Priors record). No source says how the
35-structure maps were made from the AHEAD participants, nor what distinguishes the two
parcellations of each record, `avg-bestlabel` and `avg-maxlabel`.

## Files

- `atlas-MASSP20_res-1_dseg.nii.gz`: the 63 labels on the 1 mm grid of the template (193 x 229 x
  193), 121,457 labelled voxels. The smallest structures are the posterior commissure (label 55, 17
  voxels) and the left and right lateral habenula (labels 36 and 37, 20 and 26 voxels). Before
  TemplateFlow 2.0 the file was named `res-01_atlas-MASSP20_dseg.nii.gz`. It was stored as uint8
  until December 2026 and as int16 since, with the same labels.
- `atlas-MASSP20_dseg.tsv`: one row per label (63), with the columns `index` and `name`. Before
  TemplateFlow 2.0 it was named `res-01_atlas-MASSP20_dseg.tsv`; 2.0 does not change its content.
- `atlas-MASSP20_description.json` and the row `atlas-MASSP20` of
  `tpl-MNI152NLin2009cAsym_atlases.tsv`: the name, license, authors and references of the atlas.

TemplateFlow added the table and the image on 2026-01-06 (commits 42eeb3b and 15d7c02), with no
record of how the image was made. It is the Younger record's
`ahead-massp2_avg-bestlabel_decade-18to40.nii.gz` (figshare file 50296764, md5
225eca041cb7344d8109447f7e3e7f86, the same in versions 1 and 2 of the record): float32, 394 x 466 x
378 voxels of 0.5 mm, stored in RPS order, in MNI2009b. Sampling that file by nearest neighbour at
the centres of TemplateFlow's voxels, taking MNI2009b's millimetre coordinates as this template's,
gives TemplateFlow's image exactly (0 voxels differ); each of these centres falls on the centre of
an upstream voxel. The four other parcellations compared do not: the Lifespan `avg-bestlabel` leaves
3,549 voxels different, the middle-aged 7,366, the older 9,127 and the Lifespan `avg-maxlabel`
37,874. Most likely, then, the image was copied from the Younger parcellation onto this grid with no
registration between MNI2009b and this template. Its header was most likely written by a FreeSurfer
tool (its description reads "FreeSurfer Jun 14 2023"). The 265,182 voxels of this grid that lie
outside the upstream field of view are 0.

The 63 rows of the table match the records' label list, `massp_2p0-label-list.txt` (in version 2 of
the records only), index for index, in TemplateFlow's own words: for example
"left-subthalamic-nuclei" for "3 : Subthalamic nucleus : stn : l", "left-periaqueductal-grey" for
"Periaqueductal gray", "left-pre-subiculum" for "Pre/pro subiculum", and "median-raphe-nuclei" for
"59 : Medial raphe nucleus : mrn : lr". No source gives TemplateFlow's wording. The table has no
colours.

The records also distribute the average and standard deviation of each structure's probability map,
the `avg-maxlabel` parcellation and maps of the maximum probability, which TemplateFlow does not
hold, nor the Lifespan, middle-aged and older atlases.

## License

CC BY 4.0 (`CC-BY-4.0`; text at `tf::docs/licenses/CC-BY-4.0.txt`), the license of the Younger
record (https://doi.org/10.21942/uva.27291963.v2: `"license": {"value": 1, "name": "CC BY 4.0"` in
its figshare metadata). All five MASSP 2.0 records carry the same license.

## References

- Bazin PL, Alkemade A, Mulder MJ, Henry AG, Forstmann BU (2020). Multi-contrast anatomical
  subcortical structures parcellation. eLife 9:e59430. https://doi.org/10.7554/eLife.59430
- Bazin PLEA, Alkemade A, Miletic S, Forstmann BU (2025). MASSP 2.0 Younger Probabilistic Atlas
  (version 2). University of Amsterdam / Amsterdam University of Applied Sciences. Dataset.
  https://doi.org/10.21942/uva.27291963.v2
