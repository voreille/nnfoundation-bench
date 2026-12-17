# nnFoundation classification protocol (arXiv:2609.26924)

Notes from the v1 HTML paper, read 2026-11-12.

## Models
- Two models: nnFoundation CNN and nnFoundationViT (transformer).
- Pretrained on 2.1M CT/MR/PET volumes from 125 datasets (Human Radiome Project).
- Pretraining code: https://github.com/MIC-DKFZ/nnssl.
- Weights: https://huggingface.co/MIC-DKFZ/nnFoundationCNN (ResEnc-L, 102M) and
  https://huggingface.co/MIC-DKFZ/nnFoundationViT (PrimusX, 674M).
- Classification fine-tuning code: https://github.com/MIC-DKFZ/image_classification
  (package `glovita`, docs/nnfoundation.md).
- The checkpoints' `adaptation_plan.json` says: input is single-channel, z-score normalised
  (`ZScoreNormalization`, no mask), not resampled by the model (pretraining data was at
  ~1 mm), read with SimpleITK with no transpose, and the recommended patch size is 192^3.

## Classification fine-tuning
- Inputs resampled to **1 mm isotropic**, **192x192x192 crop around the target region**.
  Target regions come from TotalSegmentator (organs) or HD-BET (brain).
- Encoder -> adaptive average pooling -> MLP head. Full fine-tuning.
- AdamW, mixed precision, default nnU-Net augmentations.
- 100 epochs x 50 steps, effective batch size 32 (gradient accumulation).
  Linear warm-up over the first 10% of epochs, then cosine decay.
  The reduced-compute setting uses 20 epochs.
- Peak LR tuned per model on an internal CT-RATE validation split (Table 1):
  **nnFoundationCNN 3e-4, nnFoundationViT 1e-4** (others up to 1e-1 for CURIA).
- Split: **40/10/50 train/val/test**. CT-RATE uses its official test split.
- Metric: **AUROC**. Results are summarised by mean rank across datasets.

## Classification datasets (Table 9)
| Dataset          | Cases | Modality | Anatomy | Role |
|------------------|------:|----------|---------|------|
| RSNA Spine       | 2019  | CT  | spine   | development |
| MRNet            | 1370  | MR  | knee    | development |
| CT-RATE          | 25000 | CT  | chest   | test |
| RSNA Aneurysm    | 4344  | CTA | brain   | test |
| RSNA Hemorrhage  | 18938 | CT  | brain   | test |
| STOIC 2021       | 2000  | CT  | chest   | test |
| ODELIA           | 1022  | MR  | breast  | test |
| LLD-MMRI2023     | 498   | MR  | abdomen | test |
| KiTS Liver       | 489   | CT  | abdomen | test |
| KiTS Pancreas    | 489   | CT  | abdomen | test |

Table 9 lists the ODELIA anatomy as "chest". The text's "8 classification
datasets" matches the 8 test rows; RSNA Spine and MRNet were used only for development.

## Our implementation and deviations
- Trainer: glovita at a pinned commit. Settings follow its nnFoundation example:
  AdamW, weight decay 0.01, `init_std` 0.01 head, best checkpoint by val AUROC, batch size 1
  with gradient accumulation up to 32. Warm-up is 10% of epochs.
- **Fixed-length epochs:** glovita's `train_steps_per_epoch` only truncates epochs. With
  ~200 training cases, 100 "epochs" would be ~600 optimizer steps instead of the paper's
  5000. `modeling/glovita_entry.py` repeats the training cases so each epoch holds
  50 x 32 samples.
- Precision: bf16. The paper says "mixed precision" and glovita's example uses fp16.
- Normalisation: z-score with the mean/std of the whole original scan, as nnU-Net/nnssl
  preprocessing does before patch sampling. The paper does not say whether the stats come
  from the scan or the crop.
- Orientation: crops are resampled into an identity-direction grid. nnU-Net does not
  reorient, but KiTS23 stores a permuted direction matrix, and most pretraining CTs are
  near-identity.
- Splits: 5 repeated stratified 40/10/50 splits (seeds 12345+i), used as glovita folds.
  The paper does not say how many it used.
- TotalSegmentator ROIs: fast (3 mm) model on a 3 mm input resampled by us with SimpleITK,
  mask kept at 3 mm (D18). Crop centres differ from TotalSegmentator's own native-grid
  output by ~2 mm. The paper does not say which TotalSegmentator model or settings it used.
- Metric: AUROC computed with sklearn from the softmax P(class 1) in glovita's
  `predictions.pt`.
- Other frozen encoders (baselines, not the paper's protocol): the 2D slice encoders
  (DINOv2, Curia, D38-D42) and CT-FM (3D, D45) read the QC crops in physical units, not the
  z-scored arrays, and map them to [0, 1] with their own windows. CT-FM: CT -1024 to 2048
  HU (its own), PET SUV 0-20 and MR per-volume percentiles (out of domain, our
  assumption); `ctfm_native` uses its pre-training patch (central 72 x 128 x 128 mm, 3 mm
  slices by averaging blocks of 3 slices).
- FOMO25 (3D brain MRI, D47), MR tasks only: the QC crop in MR units scaled as in its
  pre-training (foreground = above the volume minimum, clip at the foreground 99th
  percentile, min-max to [0, 1], background 0), fed as (x, y, z) RAS (our crops are (z, y, x)
  LPS) and the map turned back to LPS. Four feature types: the bottleneck, `mu_shared`,
  `mu_modality` and their concatenation. `_native` variants use the central 64³ (its
  pre-training patch). Body MRI (LLD-MMRI, MRI organs) is out of domain.

## Open questions
- **KiTS Liver / Pancreas labels are not defined in the paper.** For liver we
  currently use the KiTS23 clinical comorbidities `mild_liver_disease OR
  moderate_to_severe_liver_disease` (10/489 positives, so the 50% test split has
  about 5 positives). KiTS23 metadata has no pancreas field, which suggests the
  authors derived labels from another source (reports? lesion annotations?). Ask the
  authors or check the nnssl downstream repos.
- Do the authors use one split or several seeds? The paper says only "40/10/50".

## Our own tasks (not in the paper)
### `hecktor_hpv_pet_gtvp`
- Data: curated HECKTOR subset for HPV status (EUVIP 2024), DICOM CT + PET + SEG
  (segment 1 GTVp, 2 GTVn, defined on CT). Converted with okapy: PET to SUVbw.
- Baseline: PET only, 192^3 at 1 mm centred on the GTVp bounding box, z-scored like
  pretraining. Cases without GTVp are excluded. Combining CT/PET/GTVn is future work.
- Labels: `hecktor2022_HPV_outcomesBalanced_nospaces.csv` (`PatientID`, `Outcome`), with
  102 patients and 52 positive. `Outcome` 1 = HPV positive (confirmed).
- **Centre confounding.** HPV prevalence by centre: MDA 30/31, CHUM 7/8, HGJ 7/17, CHUS 2/8,
  CHUV 1/4, CHUP 5/34. Predicting from the centre alone (`group_prior`) gives a test AUROC
  of 0.84 ± 0.01 over the 5 splits. Splits stratify on centre x label (strata smaller than
  4 are merged into their label group). A leave-one-centre-out evaluation would remove
  this shortcut; it is not implemented yet.
- Folder names carry a curation index (`CHUM-029-86`); the label key is the DICOM
  PatientID (`CHUM-029`).

### `mrnet_<target>_<plane>` (paper: development dataset, details not given)
- Data: public MRNet release (1250 of the paper's 1370 exams; the test set is withheld).
  The `.npy` series have no geometry. We assume 0.625 mm in-plane spacing and 4 mm slice
  spacing (ASSUMPTION, estimated from anatomy) and reorient to (S-I, A-P, L-R).
- Deviations: there are no ROI masks, so the crop is centred on the series and holds the
  whole series. The z-score uses the whole series, whose intensities were already
  standardised to 0-255 by the MRNet authors. Single centre, so splits stratify on the label.
- The paper's target is only "pathology". `abnormal` is the closest match; `acl` and
  `meniscus` are also provided.
- Redivis label CSVs have no header. Read naively, the first exam (`_0000,_1`) becomes the
  column names, and that exam is dropped.


### `lld_mmri_malignant_<phase>` (paper: test dataset, target not given)
- Data: MedSAM2 release of LLD-MMRI 2023 (HF `wanglab/LLD-MMRI-MedSAM2` @ `b7e8da56`):
  498 patients x 8 series, 3D lesion masks per series. One task per series (D15).
- Deviations: the crop is centred on the lesion mask, not on a TotalSegmentator organ.
  Intensities are the MedSAM2 uint8 0-255 rescaling, not the original values.
- Label (ASSUMPTION): malignant (HCC, ICC, metastasis; 266) vs benign (232), from the
  dataset's own grouping. The challenge itself is 7-class.
- Paper results (arXiv HTML, Table 14 full fine-tuning, Table 31 20 vs 100 epochs; AUROC,
  95% CI): nnFoundation ViT 0.752 (0.714-0.786; 20 epochs 0.724), CNN 0.549, ViT scratch
  0.690, CNN scratch 0.707, CURIA 0.729, CTFM 0.723, VISTA3D 0.767, MERLIN 0.774 (best),
  VOCO 0.731, SwinUNETR 0.675, MISFM 0.500. **The paper's task is most likely the 7-class
  one:** the constant model (MISFM) has AUPRC 0.143 = 1/7, so the AUROC is a one-vs-rest
  macro average over 7 classes. Not comparable with our binary target. Phases / channels
  used are not stated (Table 9: "pathology", 498 cases).

### `stoic_<severe|covid>` (paper: test dataset, target not given)
- Data: STOIC 2021 public training set, 2000 CT (.mha, HU), `metadata/reference.csv`.
- Crop centred on the lungs (TotalSegmentator lobes, union); the lungs exceed 192 mm.
- Label (ASSUMPTION): `probSevere` (challenge primary) and `probCOVID`, both 0/1.

### `rsna_spine_fracture` (paper: development dataset)
- Data: RSNA 2022 Cervical Spine Fracture Detection, 2019 training CT studies, read from
  the Kaggle zip and cached as NIfTI (D17).
- Crop centred on C1-C7 (TotalSegmentator, union). Label (ASSUMPTION): `patient_overall`.
- Deviation: CT below -1024 HU (scanner padding outside the reconstruction circle, ~22% of
  each scan) is clamped to -1024 before the z-score (D19).

### `hecktor2022_rfs_<ct|pet>` (not in the paper: survival, our own task)
- Data: HECKTOR 2022 training (524 patients, 7 centres) and test (359, 3 centres; ground
  truth released after the challenge), pooled: the 827 patients with an endpoint, 174
  relapses (D26). NIfTI from the organisers: CT in HU, PET in SUV, masks GTVp = 1, GTVn = 2.
- Crop centred on GTVp ∪ GTVn (fits in 192 mm in every case); PET and CT share the centre,
  so their crops are on the same grid. The exported mask keeps labels 1/2.
- Target: recurrence-free survival (`RFS` days, `Relapse` event), challenge Task 2.
- Deviations: not a classification task, so it needs a survival probe and the C-index
  instead of AUROC; glovita fine-tuning (classification only) does not apply as is. CT
  below -1024 HU is clamped, as for RSNA (D19). Splits stratify on centre x event.

### `brats_gbm_<sequence>` (not in the paper)
- Data: BraTS 2024 adult glioma, post-treatment (Synapse). Images are already 1 mm,
  co-registered and skull-stripped (182 x 218 x 182). One task per sequence (D28).
- Crop centred on the whole tumour (seg labels 1+2+3); background 0 is the pad value.
- Label (ASSUMPTION): glioblastoma vs astrocytoma or oligodendroglioma, from the metadata
  xlsx; Glioma NOS and Other excluded. Earliest scan per patient. Splits stratify on site x
  label.

### `upenn_os_<sequence>` (not in the paper)
- Data: UPENN-GBM (TCIA), pre-operative studies, BraTS 2021 layout (1 mm, skull-stripped).
  One task per sequence (D31). Survival labels from a QuantImage2 export (452 deceased).
- Crop centred on the whole tumour (labels 1+2+4): expert-corrected mask, else automatic.
- Label (ASSUMPTION): overall survival >= 1 year for the AUROC probes; time and event for the
  Cox probes (C-index, D32). The paper has no survival task.

### `hecktor22_rfs_<pet|ct>` (not in the paper; 2-year variant of `hecktor2022_rfs_*`)
- Data: HECKTOR 2022 challenge release (NIfTI), training and test cohorts pooled, 9 centres.
  PET in SUV on its own grid, CT in HU; GTVp mask on the CT grid, resampled in physical
  space like every other task (D34).
- Crop centred on GTVp; cases without GTVp are excluded. Pad: PET 0 SUV, CT -1024 HU.
- Label (ASSUMPTION): recurrence within 2 years; patients censored before 2 years are
  dropped. Time and event (RFS) for the Cox probes (C-index, D32). Splits stratify on
  centre x label. The paper has no survival task.
- Official split (D37): `hecktor22_rfs_<pet|ct>_official` and `hecktor2022_rfs_<ct|pet>_official`
  keep the challenge's train/test cohorts (test: CHB, MDA, USZ) as one fold, 20% of train as
  val, so results can be set next to the challenge leaderboard.

### `totalseg_<ct|mri>_organs` (not in the paper; Curia-2 organ recognition A1/A2)
- Data: TotalSegmentator CT v2.0.1 (1228 scans, 117 structures) and MRI v2.0.0 (616 scans,
  50 structures), expert masks for every structure (D43).
- A sample is one (scan, organ): 192³ crop centred on the organ's bounding-box centre, cut at
  extract time from the whole scan (1 mm, LPS, z-scored with whole-scan mean/std like every
  other task). Pad: CT -1024 HU, MRI 0, z-scored with the scan's statistics.
- Label: the organ's class, multi-class. CT class set (ASSUMPTION): the 97 TotalSegmentator
  v1 classes present in v2 plus v2's merged `heart` (98); MRI: all 50. Organs < 1000 mm³ are
  not samples. Splits on scans. Headline metric balanced accuracy (not AUROC).
- Deviation: probe-only, no fine-tuning (glovita keys samples by image file).
- Many v2.0.1 NIfTI headers (CT and some masks) have sform directions off orthonormal by
  ~2e-4, which ITK refuses; they are read with the nearest orthonormal direction
  (`read_image`, < 0.05 mm shift at the scan corners).
- Leakage caveat: unknown whether TotalSegmentator scans are in nnFoundation's pretraining
  set (Human Radiome). If they are, the encoder has seen these images (not the labels).
