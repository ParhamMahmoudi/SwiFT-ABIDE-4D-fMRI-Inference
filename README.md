# SwiFT HCP Sex-Classification Inference on ABIDE 4D Resting-State fMRI

[![Model](https://img.shields.io/badge/model-SwiFT%20swin4d__ver7-blue)](https://github.com/Transconnectome/SwiFT)
[![Dataset](https://img.shields.io/badge/dataset-ABIDE%20I-orange)](https://preprocessed-connectomes-project.org/abide/)
[![Platform](https://img.shields.io/badge/platform-Google%20Colab-yellow)](https://colab.research.google.com/)

This repository documents a **4D resting-state fMRI data analysis and cross-dataset inference** experiment using the HCP-trained sex-classification checkpoint released with [SwiFT: Swin 4D fMRI Transformer](https://github.com/Transconnectome/SwiFT). The checkpoint is applied to one preprocessed resting-state fMRI image from the **Autism Brain Imaging Data Exchange (ABIDE I)**, acquired at the **New York University (NYU)** site and distributed by the [ABIDE Preprocessed Connectomes Project (PCP)](https://preprocessed-connectomes-project.org/abide/).

The notebook does not train, fine-tune, or validate SwiFT. It prepares the ABIDE NIfTI to the checkpoint's expected tensor dimensions, loads the released HCP transformer and classifier weights, evaluates eight 20-volume windows, and compares the resulting class with the participant's phenotype entry after inference.

**Main workflow:** [Open the Jupyter notebook](SwiFT_ABIDE_NYU51057_sex_inference.ipynb). The notebook is designed to run in Google Colab with a GPU runtime.

> **Important scientific limitation:** The model was trained on HCP, not ABIDE. This is one participant from a different dataset and acquisition domain. The sigmoid outputs are uncalibrated model scores, not calibrated probabilities or clinical findings. Agreement with one participant's recorded phenotype does not demonstrate accuracy, generalization, or validity on ABIDE.

---

## Contents

- [Project objective](#project-objective)
- [Why ABIDE?](#why-abide)
- [Repository structure](#repository-structure)
- [Dataset and participant provenance](#dataset-and-participant-provenance)
- [ABIDE preprocessing pipeline](#abide-preprocessing-pipeline)
- [Input image properties](#input-image-properties)
- [SwiFT checkpoint and architecture](#swift-checkpoint-and-architecture)
- [Processing and inference workflow](#processing-and-inference-workflow)
- [Recorded result](#recorded-result)
- [Run the notebook in Google Colab](#run-the-notebook-in-google-colab)
- [Expected outputs](#expected-outputs)
- [Future Work](#future-work)
- [Scientific limitations](#scientific-limitations)
- [References](#references)

## Project objective

The goal is to demonstrate how to apply the **released HCP sex-classification checkpoint** to a 4D resting-state fMRI image from another openly available dataset. This is useful as a technical inference exercise: it shows how to inspect a NIfTI image, prepare a spatially consistent model input, restore the pretrained weights, process temporal windows, and aggregate model outputs.

The experiment is intentionally limited to one participant. It is not a cohort analysis, performance evaluation, clinical prediction system, or study of sex differences in autism.

## Why ABIDE?

ABIDE was selected for this project for several reasons.

First, it provides publicly available resting-state fMRI data and participant-level phenotypic information, allowing the HCP-trained SwiFT model to be explored on an independent dataset.

Second, the age of the participant selected for this initial experiment (21.58 years) is close to the age range of the HCP young-adult cohort (22–35 years). This provides a relatively relevant age comparison for this initial cross-dataset experiment.

Finally, ABIDE is the primary dataset I intend to continue working with in the next stage of this project. Applying the model to a larger number of ABIDE participants will provide an opportunity to investigate its generalizability across a broader cohort and different acquisition sites.

## Repository structure

```text
SwiFT_ABIDE_GitHub_Starter/
├── README.md
├── .gitignore
├── SwiFT_ABIDE_NYU51057_sex_inference.ipynb
└── figures/
    ├── mean_functional_mri.png
    └── temporal_standard_deviation.png
```

The notebook clones the original SwiFT repository during execution. The ABIDE NIfTI file is downloaded separately and stored in Google Drive. Neither the NIfTI image nor an additional copy of the model checkpoint is committed to this repository.

## Dataset and participant provenance

### ABIDE I and the Preprocessed Connectomes Project

The Autism Brain Imaging Data Exchange (ABIDE) is a multisite data-sharing initiative that provides structural and resting-state functional MRI data and associated phenotypic information. The Preprocessed Connectomes Project distributes derivatives generated using multiple preprocessing pipelines and strategies. This notebook uses one **ABIDE I functional derivative**, not raw scanner data.

**Participant and image used in this example**

| Field | Value |
|---|---|
| ABIDE participant ID (`SUB_ID`) | `51057` |
| Site (`SITE_ID`) | `NYU` |
| Functional file ID (`FILE_ID`) | `NYU_0051057` |
| NIfTI filename | `NYU_0051057_func_preproc.nii.gz` |
| Diagnosis group (`DX_GROUP`) | `2` — typically developing control in ABIDE coding |
| Age at scan (`AGE_AT_SCAN`) | `21.58` years |
| Recorded sex (`SEX`) | `2` — female in ABIDE coding |

The phenotype values above come from the participant row supplied for this example and the ABIDE phenotype table. The sex label is **not** used to construct the model input or to select a checkpoint. It is only compared with the prediction after inference.

### Exact derivative and download URL

The S3 path identifies the pipeline and strategy:

```text
https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/
    cpac/filt_noglobal/func_preproc/NYU_0051057_func_preproc.nii.gz
```

Direct download:

[NYU_0051057_func_preproc.nii.gz — official ABIDE PCP S3 file](https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/cpac/filt_noglobal/func_preproc/NYU_0051057_func_preproc.nii.gz)

The notebook expects this file in Google Drive at:

```text
/content/drive/MyDrive/fmri/NYU_0051057_func_preproc.nii.gz
```

If you use a different location, change `nii_path` in the notebook. The image is intentionally excluded from GitHub because it is a large neuroimaging data file and should be obtained from the source distribution.

## ABIDE preprocessing pipeline

The selected derivative is **C-PAC / `filt_noglobal`**.

- **C-PAC** means Configurable Pipeline for the Analysis of Connectomes.
- **`filt_noglobal`** means band-pass filtering is applied and global signal regression is not applied.
- The ABIDE PCP C-PAC documentation describes functional preprocessing that includes slice-timing correction, motion correction, skull stripping, intensity normalization, nuisance-signal regression, and transformation to standard MNI space.
- The `filt_noglobal` strategy applies band-pass filtering in the 0.01–0.1 Hz range, while omitting global signal regression.

The workflow begins from the released `func_preproc` derivative. It does **not** repeat the original C-PAC motion correction, slice-timing correction, nuisance regression, band-pass filtering, or nonlinear spatial normalization. The additional steps in this notebook are specific to preparing the already-preprocessed image for the SwiFT checkpoint: resampling to a 2 mm MNI reference grid, cropping/padding to the model's spatial size, and global Z-normalization.

Official documentation:

- [ABIDE preprocessing strategies](https://preprocessed-connectomes-project.org/abide/Pipelines.html)
- [C-PAC functional and structural preprocessing](https://preprocessed-connectomes-project.org/abide/cpac.html)
- [ABIDE download guide](https://github.com/preprocessed-connectomes-project/abide/blob/master/download_abide_preproc_guide.txt)

## Input image properties

The notebook inspected the downloaded NIfTI with NiBabel. The recorded header values were:

| Property | Value |
|---|---|
| Original 4D shape | `(61, 73, 61, 176)` |
| Spatial voxel size | `3 × 3 × 3 mm` |
| Fourth-dimension spacing | `2.0` in the NIfTI header |
| Header units | spatial: `mm`; temporal: `unknown` |
| Orientation from affine | `('L', 'A', 'S')` |
| Affine | see below |

```text
[[-3.  0.  0.  90.]
 [ 0.  3.  0. -126.]
 [ 0.  0.  3.  -72.]
 [ 0.  0.  0.    1.]]
```

The NIfTI `pixdim[4]` is `2.0`, but its temporal unit is recorded as `unknown`. The NYU ABIDE acquisition protocol is reported with TR = 2000 ms in site-level acquisition documentation; the notebook itself does not change the temporal sampling. HCP S1200 resting-state data were acquired with TR = 720 ms and 2 mm isotropic voxels. This acquisition difference is important when interpreting a cross-dataset prediction.

## SwiFT checkpoint and architecture

The notebook uses the checkpoint provided by the official upstream repository:

```text
SwiFT/pretrained_models/hcp_sex_classification.ckpt
```

The upstream SwiFT README identifies this file as the model trained from scratch for the sex-classification task on HCP. The checkpoint inspected in this experiment was approximately **49.58 MB**.

The checkpoint hyperparameters recorded in the file were:

| Parameter | Value |
|---|---|
| Model | `swin4d_ver7` |
| Downstream task | `sex` |
| Input size | `[96, 96, 96, 20]` |
| Sequence length | `20` volumes |
| Patch size | `[6, 6, 6, 1]` |
| Embedding dimension | `36` |
| Depths | `[2, 2, 6, 2]` |
| Attention heads | `[3, 6, 12, 24]` |
| Classifier head version | `v1` (`clf_mlp`) |
| Multiplier | `2` |

### Loading the complete classifier

The saved Lightning checkpoint contains parameter groups under `model.*` and `clf.*`, as well as `model.head.*` parameters. In the current upstream model construction used by this notebook:

1. `model.*` parameters (excluding the internal `model.head.*` entries) are loaded into `swin4d_ver7`.
2. The learned `clf.*` parameters are loaded into the separate `clf_mlp` classification head.
3. Both `load_state_dict(..., strict=True)` calls report that all expected keys match.

This is important: the notebook restores the trained classification head rather than creating a randomly initialized head. The notebook uses the checkpoint's saved hyperparameters to construct the model components.

Upstream source: [Transconnectome/SwiFT](https://github.com/Transconnectome/SwiFT), especially `pretrained_models/`, `project/module/models/`, and `project/module/pl_classifier.py`.

## Processing and inference workflow

### 1. Resample to the MNI152 2 mm reference grid

The input is already spatially normalized to MNI space. The notebook loads Nilearn's MNI152 2 mm template and uses `nilearn.image.resample_to_img` to resample the complete 4D image onto that grid. It does not perform new registration.

Recorded dimensions:

| Image | Shape |
|---|---|
| Original ABIDE image | `(61, 73, 61, 176)` |
| Nilearn MNI152 2 mm reference | `(99, 117, 95)` |
| Resampled ABIDE image | `(99, 117, 95, 176)` |

A temporal standard-deviation map is also calculated and visualized as a basic functional-data quality inspection. It is not a brain segmentation or a statistical activation map.

### 2. Crop and pad to the model's spatial input size

The model expects `96 × 96 × 96` spatial voxels. The notebook loads the MNI152 2 mm brain mask, resamples the mask to the functional image grid using nearest-neighbor interpolation, and calculates the mask bounding box. A 96-voxel crop is centered on that bounding box for dimensions large enough to crop; dimensions smaller than 96 are padded.

For this participant:

- Cropped data shape before padding: `(96, 96, 95, 176)`.
- One voxel is padded along the third spatial axis.
- Final prepared array: `(96, 96, 96, 176)`.
- Data type after preparation: `float16`.
- Reference MNI152 brain-mask coverage reported by the notebook: **100%**.

The 100% coverage result refers to the **MNI152 reference brain mask** used to define the crop. It is not a subject-specific segmentation or proof that the resampled ABIDE image has exactly the same field of view or preprocessing as HCP.

### 3. Global Z-normalization

The notebook treats zero-valued voxels as background, calculates one mean and standard deviation over all nonzero values in the cropped 4D image, and applies:

\[
Z = \frac{X - \mu}{\sigma}
\]

Background voxels are replaced with the minimum normalized non-background value, then the image is cast to `float16`.

Recorded statistics before normalization:

| Quantity | Value |
|---|---:|
| Global mean | `0.024008313` |
| Global standard deviation | `35.12003` |

Recorded non-background values after normalization had mean approximately `0` and standard deviation `1`.

### 4. Construct 20-volume sequences

The full scan has 176 time points. With a 20-volume sequence length and a 20-volume step, the notebook creates eight non-overlapping windows:

| Sequence | Python slice | Volumes used |
|---:|---|---|
| 1 | `0:20` | 0–19 |
| 2 | `20:40` | 20–39 |
| 3 | `40:60` | 40–59 |
| 4 | `60:80` | 60–79 |
| 5 | `80:100` | 80–99 |
| 6 | `100:120` | 100–119 |
| 7 | `120:140` | 120–139 |
| 8 | `140:160` | 140–159 |

The last 16 volumes (160–175) are not included in this window layout. Each individual input tensor has shape:

```text
[batch, channel, X, Y, Z, time]
[1,     1,       96, 96, 96, 20]
```

### 5. Forward pass and subject-level aggregation

For each sequence, the notebook:

1. Converts the NumPy array to a PyTorch tensor.
2. Adds batch and channel dimensions.
3. Runs the transformer in evaluation mode under `torch.inference_mode()`.
4. Passes the transformer features to the trained classification head.
5. Stores the one-value sequence logit.

The notebook averages the eight logits, then applies the sigmoid function:

\[
\bar{z} = \frac{1}{8}\sum_{i=1}^{8} z_i,
\qquad
s = \frac{1}{1 + e^{-\bar{z}}}
\]

The implementation maps the positive class to male and the negative class to female. The sigmoid output is an uncalibrated model score. It should not be described as a calibrated probability or confidence estimate.

## Recorded result

The saved notebook output for participant `NYU_0051057` is:

| Metric | Recorded value |
|---|---:|
| Number of evaluated sequences | `8` |
| Mean sequence logit | `-10.9678` |
| Predicted class | **Female** |
| Male sigmoid score | `0.001725%` |
| Female sigmoid score | `99.998275%` |
| ABIDE phenotype `SEX` field | `2` — female |

Per-sequence logits:

```text
Sequence 1: -10.9141
Sequence 2: -11.2969
Sequence 3: -11.0625
Sequence 4: -10.7266
Sequence 5: -11.1719
Sequence 6: -10.5078
Sequence 7: -11.1875
Sequence 8: -10.8750
```

The predicted class agrees with the phenotype `SEX = 2` for this participant. This is a single observed agreement, not a performance estimate. No accuracy, sensitivity, specificity, calibration, or generalization metric can be calculated from one example.

### Quality-control figures

**Mean functional image**

![Mean functional MRI](figures/mean_functional_mri.png)

**Temporal standard-deviation map**

![Temporal standard-deviation map](figures/temporal_standard_deviation.png)

These figures are visual QC outputs saved from the notebook. They are not diagnostic images or group-level statistical results.

## Run the notebook in Google Colab

### Prerequisites

- A Google account with access to Google Colab and Google Drive.
- A Colab GPU runtime (the saved notebook was run with a GPU; GPU model and availability depend on Colab allocation).
- The ABIDE NIfTI file downloaded from the official URL above and stored in Google Drive.
- Internet access in Colab to clone the upstream SwiFT repository and install packages.

### Step-by-step instructions

1. **Open the notebook.** Upload `SwiFT_ABIDE_NYU51057_sex_inference.ipynb` to GitHub, then use GitHub's **Open in Colab** option, or upload it directly to [Google Colab](https://colab.research.google.com/).
2. **Select a GPU.** In Colab choose `Runtime → Change runtime type → T4 GPU` (or another available GPU). The specific GPU is assigned by Colab and is not guaranteed.
3. **Run the repository setup cells.** The notebook clones `https://github.com/Transconnectome/SwiFT`, installs helper packages, and creates the upstream `py39` Conda environment from `envs/py39.yaml`.
4. **Check the active kernel.** The notebook separately reports the active Colab Python/PyTorch version and whether that kernel can see CUDA. The direct model import and inference cells run in the active notebook kernel; creating the Conda environment does not switch the notebook kernel to Python 3.9.
5. **Download the ABIDE scan.** Download `NYU_0051057_func_preproc.nii.gz` from the exact S3 URL in [Dataset and participant provenance](#dataset-and-participant-provenance). Place it in `MyDrive/fmri/` or another Drive folder.
6. **Mount Google Drive.** Authorize the Drive mount when prompted.
7. **Set `nii_path`.** The default is `/content/drive/MyDrive/fmri/NYU_0051057_func_preproc.nii.gz`. Edit this variable if your file is stored elsewhere.
8. **Run all remaining cells in order.** The checkpoint is obtained by cloning the upstream repository and is expected at `SwiFT/pretrained_models/hcp_sex_classification.ckpt`.
9. **Review the output.** Compare the printed image dimensions, checkpoint loading messages, crop coverage, eight sequence logits, and final subject-level score with the recorded output above.

### Environment notes

The upstream SwiFT environment file is `envs/py39.yaml`. In the recorded setup, its verification cell printed:

```text
PyTorch:             2.0.1+cu117
PyTorch Lightning:   1.9.1
CUDA available:      True
```

These are the values reported by the created Conda environment in the recorded run. The active Colab notebook kernel is checked separately because Colab's preinstalled Python and PyTorch versions can change over time. Do not assume a particular GPU is always available.

### Expected key outputs

The saved run reported:

```text
Original shape: (61, 73, 61, 176)
Resampled shape: (99, 117, 95, 176)
Cropped shape: (96, 96, 95, 176)
Final model-prepared shape: (96, 96, 96, 176)
Sequence count: 8
Mean logit: -10.9678
Predicted class: Female
```

If your output differs, first check the upstream SwiFT commit, Colab/PyTorch version, checkpoint file, NIfTI file, `nii_path`, and whether the cells were executed in order.

## Future Work

The next steps of this project will focus on extending the current analysis to larger datasets and exploring the application of the SwiFT architecture to Alzheimer's disease research.

### 1. Large-Scale Evaluation on ABIDE

The first step is to apply the HCP-trained SwiFT sex-classification model to a larger number of participants from the ABIDE dataset.

The objective is to investigate how well the pretrained model generalizes to a larger, independent cohort. Model predictions will be compared with the recorded phenotype labels, and performance will be evaluated using appropriate classification metrics, such as:

- Accuracy and balanced accuracy
- Sensitivity and specificity
- ROC-AUC

The evaluation will also consider differences between acquisition sites, imaging protocols, and data quality.

### 2. Alzheimer's Disease Classification Using ADNI

The next step is to explore the application of the SwiFT architecture to the Alzheimer's Disease Neuroimaging Initiative (ADNI) dataset.

The main objective is to develop a classification model that distinguishes participants with Alzheimer's disease (AD) from cognitively unimpaired controls.

This will require adapting or fine-tuning the SwiFT architecture using ADNI neuroimaging data and diagnostic labels. The HCP-trained sex-classification checkpoint used in the current project cannot directly perform Alzheimer's disease classification; a disease-specific classification head and appropriate model training will be required.

Participants with mild cognitive impairment (MCI) will need to be handled separately or excluded from the initial binary classification, depending on the study design.

The ultimate goal is to investigate the potential of 4D fMRI-based deep learning models for neurodegenerative disease classification.

## Scientific limitations

1. **Cross-dataset domain shift.** The checkpoint was trained on HCP; the test scan comes from ABIDE NYU. Acquisition protocol, scanner, preprocessing, voxel size, temporal sampling, and population differences can affect the learned representation.
2. **Spatial resolution.** The original ABIDE image is 3 mm isotropic. Resampling to a 2 mm grid interpolates the image but does not restore spatial information that was not acquired.
3. **Temporal sampling.** The NYU ABIDE acquisition protocol reports TR = 2.0 s, whereas HCP S1200 resting-state fMRI uses TR = 0.72 s. The NIfTI header in this example stores a fourth-dimension spacing of `2.0` but declares temporal units as `unknown`; the notebook does not temporally resample the data. A 20-volume ABIDE window therefore does not represent the same elapsed time as a 20-volume HCP window.
4. **Preprocessing mismatch.** The ABIDE input is C-PAC `filt_noglobal`. The HCP checkpoint was trained with HCP data and its associated preprocessing conventions. Similar MNI alignment and tensor dimensions do not make the signal distributions equivalent.
5. **Crop interpretation.** The reported 100% coverage is calculated using the MNI152 reference brain mask, not a subject-specific brain mask. It does not demonstrate exact equivalence with the HCP spatial field of view.
6. **Single-subject observation.** One prediction and one agreement with the phenotype label cannot estimate model performance or cross-dataset generalization. A proper evaluation would require a prespecified cohort, independent labels, quality control, a suitable evaluation design, and metrics with uncertainty estimates.
7. **Uncalibrated scores.** The sigmoid score is a transformation of the classifier logit. It is not shown to be calibrated on ABIDE and should not be interpreted as a literal probability that the class is correct.
8. **Not for clinical use.** This notebook is an educational/research coding demonstration. It is not intended for diagnosis, clinical decision-making, or individual assessment.

## References

1. Kim, P. Y., Kwon, J., Joo, S., Bae, S., Lee, D., Jung, Y., Yoo, S., Cha, J., & Moon, T. (2023). **SwiFT: Swin 4D fMRI Transformer.** *Advances in Neural Information Processing Systems, 36*. [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8313b1920ee9c78d846c5798c1ce48be-Abstract-Conference.html) · [Code](https://github.com/Transconnectome/SwiFT).
2. Craddock, R. C., Benhajali, Y., Chu, C., Chouinard, F., Evans, A., Jakab, A., Khundrakpam, B. S., Lewis, J. D., Li, Q., Milham, M., Yan, C., & Bellec, P. (2013). **The Neuro Bureau Preprocessing Initiative: open sharing of preprocessed neuroimaging data.** [ABIDE Preprocessed Connectomes Project](https://preprocessed-connectomes-project.org/abide/).
3. [ABIDE C-PAC preprocessing documentation](https://preprocessed-connectomes-project.org/abide/cpac.html).
4. [ABIDE preprocessing pipeline and strategy comparison](https://preprocessed-connectomes-project.org/abide/Pipelines.html).
5. [ABIDE phenotype table (`Phenotypic_V1_0b_preprocessed1.csv`)](https://github.com/preprocessed-connectomes-project/abide/blob/master/Phenotypic_V1_0b_preprocessed1.csv).
6. [Human Connectome Project S1200 Release Reference Manual](https://humanconnectome.org/storage/app/media/documentation/s1200/HCP_S1200_Release_Reference_Manual.pdf).
7. [NYU ABIDE site acquisition parameters](https://www.medrxiv.org/content/10.1101/2024.10.20.24315248v1) (site-level protocol table).

### SwiFT citation

```bibtex
@inproceedings{kim2023swift,
  title     = {SwiFT: Swin 4D fMRI Transformer},
  author    = {Kim, Peter Yongho and Kwon, Junbeom and Joo, Sunghwan
               and Bae, Sangyoon and Lee, Donggyu and Jung, Yoonho
               and Yoo, Shinjae and Cha, Jiook and Moon, Taesup},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  pages     = {42015--42037},
  year      = {2023}
}
```

## Data, checkpoint, and licensing notes

- Do not commit the ABIDE NIfTI file, phenotype spreadsheets, other participants' data, generated `.pt` volumes, or checkpoints to this repository. The `.gitignore` is configured to exclude common neuroimaging and model artifact extensions.
- The ABIDE image is linked to the official public PCP distribution. Follow ABIDE/INDI data-use requirements and cite the dataset appropriately.
- The HCP sex-classification checkpoint is provided by the upstream SwiFT repository. Do not redistribute it separately unless its maintainers' terms permit it.
