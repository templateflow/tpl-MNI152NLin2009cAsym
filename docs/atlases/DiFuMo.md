# DiFuMo: dictionaries of functional modes

DiFuMo (Dadi et al., 2020) is a set of five atlases of 64, 128, 256, 512 and 1024 functional modes:
soft, non-negative maps of brain regions, which may overlap, learned from fMRI data to extract
functional signals. In the authors' words, "These dictionaries of functional modes (DiFuMo) are
trained on millions of fMRI functional brain volumes of total size 2.4TB, spanned over 27 studies
and many research groups." Each mode is named after the anatomical structure it overlaps most. The
authors distribute each atlas at 2 mm and at 3 mm, and TemplateFlow holds both, as the authors made
them.

## Methods

The training data were "BOLD time-series from 25 different task-based fMRI studies and 2 resting
state studies, adding up to 2 192 functional MRI recording sessions", taken from OpenNeuro (Dadi et
al., 2020). The authors preprocessed them with fMRIPrep and checked their quality with MRIQC; "All
the fMRI images are transformed to MNI template space." They learned the modes from a brain mask
"that intersect the signal from all the resampled images", computed with Nilearn.

The modes are the dictionary of a matrix factorization: the authors model the data matrix as the
product of a dictionary of k spatial maps and their loadings, and learn the dictionary with
stochastic online matrix factorization (SOMF; Mensch et al., 2018). The maps are constrained to be
non-negative, with an ℓ1 norm of at most 1, and a regularization parameter λ controls their
sparsity. The authors propose the modes learned with λ = 0.001, "that are spatially localized with
minimal spatial overlap", for k = 64, 128, 256, 512 and 1024. They used "a subsampling ratio value
r = 12, run the algorithm on a single epoch, and use a learning rate β = 0.92".

"We name each mode from the anatomical structure that it most overlaps with. When the overlap was
weak, a trained neuroanatomist (AMS) looked up the structure in standard classic anatomy references"
(Dadi et al., 2020). The reference atlases were the Harvard-Oxford, Destrieux, MIST, Johns Hopkins
University (JHU) and Diedrichsen atlases. The tables of the authors' repository add, for each mode,
the network of Yeo et al. (2011), out of 7 and out of 17, that it overlaps most, and its overlaps
with gray-matter, white-matter and CSF maps, to help pick modes in gray matter.

## Evaluation

The authors compared the modes with other functional atlases and with voxel-level analyses in
"stimuli decoding from 12,334 brain responses, standard GLM analysis of fMRI across sessions and
individuals, extraction of resting-state functional-connectomes biomarkers for 2,500 individuals,
data compression and meta-analysis over more than 15,000 statistical maps". They report that
"Analyses on high-dimensional modes achieve similar statistical performance as at the voxel level,
but with much reduced computational cost and higher interpretability." (Dadi et al., 2020).

## Files

- `atlas-DiFuMo_scale-{64,128,256,512,1024}_res-5_probseg.nii.gz`: the 2 mm maps, one volume per
  mode in the order of the table: float32, 104 x 123 x 104 voxels of 2 mm, with the first voxel at
  (-96, -132, -78) mm. The data lie within voxels 13 to 83, 13 to 103 and 7 to 81 (counted from 0).
- `atlas-DiFuMo_scale-{64,128,256,512,1024}_res-6_probseg.nii.gz`: the 3 mm maps, with the same
  array shape (104 x 123 x 104 voxels, now of 3 mm) and the same first voxel. The grid reaches
  (213, 234, 231) mm, and the data lie only within voxels 9 to 55, 9 to 69 and 5 to 54 (-69 to 69,
  -105 to 75 and -63 to 84 mm).
- `atlas-DiFuMo_scale-{64,128,256,512,1024}_probseg.tsv`: one row per mode, with the columns `index`
  (the volume, from 1), `name`, `yeo_networks7`, `yeo_networks17`, `gm`, `wm` and `csf`.
- `atlas-DiFuMo_scale-{64,128,256,512,1024}_probseg.json`: the description of these columns, new in
  TemplateFlow 2.0.
- `atlas-DiFuMo_description.json` and the row `atlas-DiFuMo` of
  `tpl-MNI152NLin2009cAsym_atlases.tsv`: the name, license, authors and references of the atlas.

TemplateFlow added the images and tables on 2021-08-26 (commits cd7e25c and 7b1b85d). The authors
share DiFuMo in their OSF project (https://osf.io/k8w5s/), one zip file per dimension (`64.zip` to
`1024.zip`, dated 2021-01-26). Each TemplateFlow image is byte for byte the zip member
`<k>/2mm/maps.nii.gz` (res-5) or `<k>/3mm/maps.nii.gz` (res-6): the files have the same MD5
checksums. The tables hold the values of the authors' `labels_<k>_dictionary.csv`, in the same rows
(the numbers differ only in their decimal text, by at most 1.11e-16). TemplateFlow 2.0 gives the
columns BIDS-style names (`index` for `Component`, `name` for `Difumo_names`, then `Yeo_networks7`,
`Yeo_networks17`, `GM`, `WM` and `CSF` in lower case) and removes trailing spaces from some names.
The authors computed `gm`, `wm` and `csf` as the dot product of each mode with the gray-matter,
white-matter and CSF probability maps of ICBM152 2009, as Nilearn's `fetch_icbm152_2009` gives them
(`region_labeling/brain_masks_overlaps.py` of their GitHub repository,
https://github.com/Parietal-INRIA/DiFuMo/blob/361d2f0515c12fda36dcf9d3ba56c9c626e7e01b/region_labeling/brain_masks_overlaps.py);
their README says: "The values we provide helps to pick on GM regions > 0.3 for fMRI analysis."

Neither grid is a grid of the template's other images: res-2 has 97 x 115 x 97 voxels from (-96.5,
-132.5, -78.5) mm and res-3 65 x 77 x 65 voxels from (-97, -133, -79) mm. Until TemplateFlow 2.0,
the 2 mm and 3 mm maps were nonetheless named `res-02` and `res-03`
(templateflow/tpl-MNI152NLin2009cAsym#19); TemplateFlow 2.0 names them `res-5` and `res-6`, and
`template_description.json` gives these two grids. The values are those of the dictionary maps, not
probabilities: they reach at most 0.00607.

The authors say that their atlases are "sampled to MNI space" (`difumo_labels/README.md`,
https://github.com/Parietal-INRIA/DiFuMo/blob/361d2f0515c12fda36dcf9d3ba56c9c626e7e01b/difumo_labels/README.md)
and do not name the template. Most likely it is this one. Their grids start at (-96, -132, -78) mm,
the first voxel of this template's 1 mm grid. And they preprocessed the data with fMRIPrep, whose
documentation said in 2019: "By default, fMRIPrep uses `MNI152NLin2009cAsym` as
spatial-standardization reference." (version 1.5.0,
https://github.com/nipreps/fmriprep/blob/2ee97230e54fa9e13bd801208a5f8d2c777bf520/docs/spaces.rst).
The paper gives neither the version of fMRIPrep nor its settings.

Until TemplateFlow 2.0, MNI152NLin6Asym also held five 2 mm DiFuMo images: TemplateFlow's resampling
of these (2022-01-06), most likely made with the transform
`tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-image_xfm.h5` (resampling the 64-mode maps with
it, with linear interpolation, gives images that correlate with TemplateFlow's at r = 0.9985).
TemplateFlow 2.0 removes them, and that transform too, so DiFuMo stays in this template only.

The zip of 1024 modes also holds `1024/2mm/resampled_maps.nii.gz`, an image on the same grid whose
data reach further (voxels 9 to 88, 9 to 107 and 3 to 85); the authors do not describe it, and
TemplateFlow does not hold it.

## License

CC BY 4.0 (`CC-BY-4.0`; text at `tf::docs/licenses/CC-BY-4.0.txt`), as TemplateFlow's assertion. The
authors state no license: not on their OSF project, on its site, in their GitHub repository or in
the zip files. Nilearn's documentation of its DiFuMo fetcher (version 0.7.1) says "Licence: usage is
unrestricted for non-commercial research purposes."; that statement is Nilearn's, not the authors'.

## References

- Dadi K, Varoquaux G, Machlouzarides-Shalit A, Gorgolewski KJ, Wassermann D, Thirion B, Mensch A
  (2020). Fine-grain atlases of functional modes for fMRI analysis. NeuroImage 221:117126.
  https://doi.org/10.1016/j.neuroimage.2020.117126
- Mensch A, Mairal J, Thirion B, Varoquaux G (2018). Stochastic subsampling for factorizing huge
  matrices. IEEE Trans Signal Process 66(1):113-128. https://doi.org/10.1109/TSP.2017.2752697
- Yeo BTT, Krienen FM, Sepulcre J, Sabuncu MR, Lashkari D, Hollinshead M, Roffman JL, Smoller JW,
  Zöllei L, Polimeni JR, Fischl B, Liu H, Buckner RL (2011). The organization of the human cerebral
  cortex estimated by intrinsic functional connectivity. J Neurophysiol 106(3):1125-1165.
  https://doi.org/10.1152/jn.00338.2011
