# Design decisions

One entry per decision: what we chose, why, and what we rejected. Numbering is
permanent. If a decision is revisited, add a new entry that supersedes the old one
instead of editing the old one. Status is one of: **active**, **superseded by Dn**,
**open**.

---

## D1. Fine-tune with the authors' trainer, glovita (active, 2026-11-12)
- **Choice:** MIC-DKFZ/image_classification (`glovita`), pinned to a fixed commit, with
  the official nnFoundation CNN/ViT checkpoints from Hugging Face, also pinned.
- **Why:** it's the authors' own fine-tuning path, so results are comparable with the
  paper. We only write data preparation, launching and evaluation.
- **Rejected:** our own training loop (risk of drifting from the paper's protocol).

## D2. Patch glovita from outside, never edit it (active, 2026-11-12)
- **Choice:** `modeling/glovita_entry.py` wraps glovita's train entry point:
  (a) fixed-length epochs of 50 × 32 samples, repeating the training cases as needed;
  (b) keep only `best.pt` and `last.pt`.
- **Why:** (a) glovita's `train_steps_per_epoch` only shortens epochs. With about 200
  training cases, 100 epochs would be about 600 optimizer steps instead of the paper's
  5000. (b) A checkpoint per epoch is about 40 GB per CNN run.
- **Rejected:** forking glovita (harder to follow upstream).

## D3. Preprocessing matches the checkpoints' `adaptation_plan.json` (active, 2026-11-12)
- **Choice:** 1 mm isotropic, 192³ crop, z-score with the whole-scan mean/std (nnU-Net
  `ZScoreNormalization`, no mask), arrays in SimpleITK (z, y, x) order. Crops are
  reoriented to an identity (LPS) direction. Areas outside the field of view are padded
  with -1024 HU (CT) or 0 SUV (PET).
- **Why:** this is what the encoders saw in pretraining, and it's the paper's
  classification protocol. We reorient because KiTS stores a permuted direction matrix.
- **Open:** whether the paper computes z-score statistics on the whole scan or on the crop.

## D4. Repeated stratified 40/10/50 splits, 5 folds (active, 2026-11-12)
- **Choice:** 5 independent 40/10/50 splits (seeds 12345 + i), used as glovita folds.
  Report the mean ± std of test AUROC.
- **Why:** the paper gives the 40/10/50 ratio but not the number of splits. Our test sets
  are small (KiTS Liver: about 5 positives), so a single split is too noisy.

## D5. Default to pretrained runs; from-scratch baselines are optional (active, 2026-11-12)
- **Choice:** `run_benchmark.sh` trains only the pretrained models; `SCRATCH=1` adds the
  random-init baselines.
- **Why:** the goal is to use the pretrained models in our pipeline, not to measure
  pretraining gains.

## D6. Focus on datasets with their own ROI masks (active, 2026-11-12)
- **Choice:** each task provides, per case, `CaseInputs(image, roi_mask, roi_label)`. The
  mask can be on another grid; everything is resampled in physical space. Prefer
  dataset-provided ROIs (`require_roi=True`: cases without a ROI are excluded and listed).
  ROI masks are exported as `processed/<task>/masks/*.b2nd` on the same 192³ grid as the
  image.
- **Why:** our pipeline is ROI-based, and the exported masks make ROI-pooling
  experiments possible.
- **Kept:** KiTS Liver uses a TotalSegmentator ROI and keeps the paper's fallback to the
  image centre. It stays as the paper-reproduction task.

## D7. HECKTOR DICOM is converted with okapy (active, 2026-11-12)
- **Choice:** okapy's conversion step (CT in HU, PET in SUVbw, one mask per SEG segment
  on the CT grid), run once per patient and cached under
  `data/interim/hecktor_euvip2024_hpv/converted/`. okapy is an editable dependency on
  `../okapy`.
- **Why:** it's our tested SUV and SEG conversion, the same as the rest of our pipeline.
  Bugs get fixed in okapy, not worked around here.

## D8. HECKTOR HPV baseline: PET only, crop centred on GTVp (active, 2026-11-12)
- **Choice:** task `hecktor_hpv_pet_gtvp`: PET SUVbw, single channel, 192³ crop centred
  on the GTVp bounding box. Labels: `Outcome` 1 = HPV positive (confirmed).
- **Why:** the simplest baseline with a single-channel input, matching how the models
  were pretrained.
- **Next (open):** CT, CT+PET channels, adding GTVn, ROI pooling.

## D9. Centre confounding in HECKTOR: centre × label splits and a centre-only baseline (active, 2026-11-12)
- **Fact:** HPV prevalence by centre: MDA 30/31, CHUM 7/8, HGJ 7/17, CHUS 2/8,
  CHUV 1/4, CHUP 5/34. Predicting from the centre alone gives AUROC 0.84.
- **Choice:** splits stratify on centre × label (strata smaller than 4 merge into their
  label group). `nnfb-predict group-baseline` reports the centre-only result
  (`group_prior`) next to the models.
- **Why:** to keep test sets comparable and to make the shortcut visible. Model AUROCs
  are read against 0.84.
- **Open:** leave-one-centre-out evaluation, which would remove the shortcut entirely.

## D10. Heavy jobs run on the host (active, 2026-11-12)
- **Choice:** full downloads, `prepare` over a whole dataset, training and full inference
  are run by the user on the host. In the container we only run tests and smoke tests on
  a few cases.
- **Why:** the container has a 64 MB `/dev/shm` (no DataLoader workers) and these jobs
  take hours.

## D11. No Makefile; uv CLIs plus one runner script (active, 2026-11-12)
- **Choice:** `nnfb-data`, `nnfb-train` and `nnfb-predict` CLIs, plus
  `scripts/run_benchmark.sh`. Skipping work that's already done lives in Python (and in
  the script's `metrics.json` check).
- **Why:** the Make targets were only aliases with no file dependencies. Training
  arguments change per run, so plain commands are clearer.

## D12. MRNet: one task per target x plane, assumed geometry, FOV as ROI (active, 2026-11-12)
- **Fact:** the public MRNet release (Stanford AIMI / Redivis, placed by hand on the NAS)
  has 1250 exams (1130 train + 120 valid; the 120-exam test set is withheld). Each exam
  has three separate uint8 `.npy` series, sagittal T2 FS, coronal T1 and axial PD, at
  256x256 with 17-61 slices. They carry **no spacing or orientation** and **no ROI masks**.
  Labels: abnormal 1008, ACL tear 262, meniscus tear 449 (not exclusive).
- **Choice:**
  - Nine tasks `mrnet_<abnormal|acl|meniscus>_<sagittal|coronal|axial>`. Each is a
    single-channel series, matching how the models were pretrained.
  - Assumed geometry (ASSUMPTION): in-plane spacing 0.625 mm, slice spacing 4 mm, and an
    axis mapping read off rendered slices. After reorientation every plane is
    (S-I, A-P, L-R).
  - The ROI is the series' field of view: the crop is centred on the volume, and the whole
    series fits in 192³ at 1 mm. The exported mask marks data vs padding. Pad value 0.
  - All 1250 public exams are pooled and split 40/10/50 with our usual 5 seeds, stratified
    on the label. The official train/valid split is not used.
- **Why:** this follows the paper's 1 mm / 192³ / 40/10/50 protocol as closely as the data
  allows. The paper lists MRNet only as a development dataset ("pathology") with no details.
- **Rejected:**
  - Stacking the three planes as channels: they are different series with no shared
    geometry, and the models take one channel.
  - Keeping the official split: its 120-exam valid set is too small for a 50% test share.
- **Open:**
  - The true spacing. MRNet's S1 Table is not online. A wrong slice spacing stretches the
    anatomy along one axis.
  - Patient leakage: 1130 train exams come from 1088 patients, and patient IDs are not
    released, so a patient can appear in both train and test.
  - MRNet has no ROI masks, so it does not fit the ROI focus of D6. It is mainly useful
    as a large, well-known MR check.

## D13. Frozen-feature linear probes next to glovita fine-tuning (active, 2026-11-12)
- **Choice:** `nnfb-features extract` loads the encoder with glovita's
  `nnFoundationEncoder`, so the weights and architecture are the same as in fine-tuning.
  It runs one bf16 forward pass per prepared crop and pools the last feature map:
  - CNN: 320 channels on a 6³ grid (32 mm cells);
  - ViT: 1056 channels on a 24³ token grid (8 mm cells).
  Poolings:
  - `mean`: equals glovita's pooled feature;
  - `roi_mean`: cells weighted by their ROI fraction;
  - `roi_margin_mean`: ROI dilated by 10 mm.
  `nnfb-features probe` then fits, per fold, a standardised L2 logistic regression with
  balanced class weights on train. C is chosen from 1e-4 to 1e2 by val AUROC; val is
  not refitted into the model, as with glovita's checkpoint selection. Results go to
  `reports/results/<task>/<model>_frozen_<pooling>_logreg/`.
- **Why:** we want to use the pretrained models as frozen feature extractors in our ROI
  pipeline. This is the cheapest way to compare poolings (minutes, not GPU-hours), and the
  results sit in the same summary as the fine-tuned runs and `group_prior`.
- **Rejected:**
  - Per-channel max pooling (whole crop or ROI). It takes each coordinate from a
    different location, so the pooled vector is not an embedding the encoder produces.
    This is arbitrary for the ViT, whose channels have no privileged basis. Only weighted
    means of real embeddings are kept. If we want to emphasise focal locations, use
    score-level max (MIL) or pick real cells instead.
  - glovita's `precomputed` encoder plus its head (an SGD-trained linear head on the
    same features). Fitting a logistic regression directly is simpler and makes tuning
    the regularisation easy.
- **Open:** the CNN's last grid is coarse (32 mm), so a small GTVp covers only 1-8
  cells. Pooling earlier stages (16 mm, 8 mm) is the obvious next step for the CNN.

## D14. Per-modality embeddings, late fusion (active, 2026-11-12)
- **Choice:** each modality (HECKTOR PET and CT, MRNet's three series) is its own
  single-channel task, with the same case IDs and splits. The frozen encoder gives
  one embedding per modality, and modalities are combined late:
  - feature level: concatenation (M2) or mean (M3) of the embeddings, then one probe;
  - score level: one probe per modality, stacked on val (M4);
  - later, learned attention across modalities (M5).
- **Why:** it matches how the models were pretrained (one channel). It also works when
  modalities share no grid (MRNet planes), lets each modality be cropped and pooled
  separately, and in our pipeline it lets us compute and cache embeddings once per modality.
- **Rejected:** early fusion as channels with the stem weights repeated / n (glovita's
  multi-channel option). With a frozen encoder it only encodes the channel average,
  and it needs a shared grid.
- **Requirement:** the tasks being fused must have identical `labels.json` and
  `splits.json`. If one modality excludes a case (for example a missing series), the
  splits differ and fusion must use the intersection with fresh splits.


## D15. LLD-MMRI: one task per MR phase, MedSAM2 lesion mask as ROI, benign vs malignant (active, 2026-11-12)
- **Fact:** the MedSAM2 release of LLD-MMRI 2023 (`wanglab/LLD-MMRI-MedSAM2`, revision
  `b7e8da56`) has 498 patients with one lesion each and eight series per patient (C-pre,
  C+A, C+V, C+Delay, T2WI, DWI, InPhase, OutPhase). Each series has its own grid (e.g. T2WI
  0.74 x 0.74 x 8 mm, arterial 0.74 x 0.74 x 2.6 mm) and its own 3D lesion mask on that grid.
  Intensities are uint8 0-255, rescaled by the MedSAM2 authors. 7 lesion classes; the
  annotation JSON groups them into benign (232) and malignant (266).
- **Choice:**
  - Eight tasks `lld_mmri_malignant_<phase>` (pre, arterial, venous, delay, t2, dwi,
    inphase, outphase). Each is single-channel, so per-modality late fusion (D14) applies.
  - ROI = the dataset's lesion mask for that series (`require_roi=True`, D6). Pad value 0.
  - Target: malignant (HCC, ICC, metastasis) vs benign (ASSUMPTION; the paper gives no
    target, and the challenge task is 7-class).
- **Why:** it ships 3D ROI masks, and it is one of the paper's test datasets.
- **Rejected:** the 7-class challenge target. Our pipeline and the paper report binary AUROC.
  A one-vs-rest task (e.g. HCC) can be added with another label function.
- **Note:** the case ID suffix (`MR177097_0`) is the lesion category (checked on 498/498),
  so case IDs carry the label. Nothing feeds them to a model, but never use them as features.
- **Open:** whether the 0-255 rescaling (per series, by MedSAM2) hurts compared with the
  original challenge intensities. Patients come from one hospital as far as we know, so
  there is no `group` column.

## D16. STOIC 2021: lungs from TotalSegmentator, targets severe and COVID (active, 2026-11-12)
- **Choice:** tasks `stoic_severe` (death or intubation at one month, the challenge's
  primary target) and `stoic_covid` (RT-PCR), from `metadata/reference.csv`
  (`probSevere`, `probCOVID`, 0/1). The crop is centred on the union of the five
  TotalSegmentator lung lobes (`require_roi=False`, image-centre fallback, as for KiTS).
  `CaseInputs.roi_label` now accepts a tuple of labels for such unions.
  `roi.segment_rois` converts non-NIfTI input (STOIC's .mha) to a temporary NIfTI.
- **Why:** paper test dataset; it has no ROI masks, so we follow the paper's
  TotalSegmentator approach. The lungs are wider than 192 mm (about 240 mm on the
  smoke-test case), so the crop covers their centre only.
- **Open:** the centre is not released, so splits stratify on the label only. Which
  target the paper used is not stated (ASSUMPTION: severe first).

## D17. RSNA Spine: read DICOM from the Kaggle zip, cervical spine from TotalSegmentator (active, 2026-11-12)
- **Choice:** task `rsna_spine_fracture`, label `patient_overall` from `train.csv`
  (ASSUMPTION; the paper lists the dataset for development only). The ~190 GB archive is
  not unpacked. Each study's `train_images/<uid>/*.dcm` is read from the zip into a
  temporary folder, read as one series with SimpleITK/GDCM (largest series if there are
  several), and cached as int16 NIfTI in HU under `data/interim/rsna_spine/nifti/`.
  The member list is cached in `zip_index.json`. ROI = union of TotalSegmentator
  vertebrae C1-C7, with the image-centre fallback.
- **Why:** unpacking would double ~190 GB on the NAS. The NIfTI cache is needed anyway
  because TotalSegmentator reads NIfTI. okapy is kept for PET/CT with SEG; a plain CT series
  needs only SimpleITK.
- **Rejected:** the 87 ground-truth `segmentations/`. They cover too few studies.
- **Open:** not tested on the real archive yet (the download was still running). Check
  slice order and HU on a few studies before the full prepare.

## D18. TotalSegmentator fast model runs on a 3 mm input we resample ourselves (active, 2026-11-12)
Applies to every TotalSegmentator ROI: KiTS liver, STOIC lungs, RSNA C1-C7.
- **Fact:** the fast model works at 3 mm. Given a full-resolution scan, TotalSegmentator
  resamples it to 3 mm, predicts, then resamples the mask back to the original grid. On a
  512 x 512 x 632 STOIC scan the two resamplings took ~40 s of a ~50 s call, and writing the
  temporary gzipped NIfTI input took another ~9 s. The prediction itself takes a few seconds.
- **Choice:** `roi.segment_rois` resamples the scan to 3 mm isotropic with SimpleITK
  (linear, same origin and direction, pad -1024) and writes it as an uncompressed temporary
  NIfTI. TotalSegmentator then runs on that. **The mask is kept on the 3 mm grid**; it is not
  resampled back. Preprocessing resamples masks in physical space, so any grid works.
  The call takes ~18 s per case (model load included) instead of ~50 s.
- **The masks are not identical to TotalSegmentator's own output, although both predict at
  3 mm:**
  1. *Different 3 mm input.* TotalSegmentator resamples with nnU-Net's code (spline
     interpolation, array stretched so the first and last voxels align with the original
     ones). We use SimpleITK (linear, 3 mm steps from the original origin). The spacing is
     the same, but the grid points sit at slightly different positions with slightly
     different values. The network is not perfectly shift-invariant, so some boundary
     voxels change label.
  2. *Different output grid.* TotalSegmentator resamples its 3 mm prediction back to the
     native grid (e.g. 0.66 mm), which gives a smoother boundary. Ours stays at 3 mm. The
     crop centre is the centre of the mask's bounding box, so it moves in 3 mm steps: up to
     ~1.5 mm of difference from this alone.
- **Measured** on STOIC case 1072 (lungs, union of the 5 lobes): centre 1.9 mm apart,
  volume 2444 ml vs 2433 ml (0.5%). Negligible for centring a 192 mm crop.
- **Consequences:**
  - The exported `masks/*.b2nd` are blocky at 3 mm. That is fine for organ-scale ROIs
    (lungs, liver, spine) in ROI-pooling experiments; the CNN's last grid is 32 mm anyway.
  - These masks are not a substitute for TotalSegmentator's native output, e.g. for organ
    volumes or small structures. For those, use `fast=False` (full model, native resampling).
  - Masks made before this change (native grid) stay valid and are reused; mixing both
    kinds in one task only moves crop centres by ~2 mm.
- **Rejected:** leaving TotalSegmentator's internal resampling (2.5x slower, about 28 h for
  STOIC's 2000 cases) and only dropping the gzip (saves ~9 s of ~50 s).
- **Open:** the model is reloaded for every case (most of the remaining ~18 s). Keeping it
  loaded, or segmenting several cases in parallel, would be the next speed-up.

## D19. RSNA Spine: read the unpacked folders, clamp CT below -1024 HU (active, 2026-11-13)
Supersedes the zip-reading part of D17; the rest of D17 stands.
- **Fact:** the archive was unpacked on the NAS (`train.csv`, `train_images/<uid>/*.dcm`,
  2019 studies) and the zip removed. On 3 studies checked: slices are sorted correctly (C1
  above C7 after conversion), spacing 0.25-0.44 mm in-plane and 0.4-0.8 mm between slices.
  About 22% of every scan lies outside the reconstruction circle and is stored as -2048,
  -3024 or -3669, depending on the scanner.
- **Choice:**
  - Read each study's folder directly. The zip index and temporary extraction are gone.
  - At conversion, clamp values below -1024 HU to -1024 (air, and `CT_PAD_VALUE`, the value
    we already use outside the field of view).
- **Why:** the padding is not tissue but enters the whole-scan z-score (D3). On one study the
  mean goes from -46 to -688 HU and the std from 389 to 1273. Because the padding value
  depends on the scanner, normalisation would too, which a model can pick up as a
  confound. After clamping: mean -257, std 530. STOIC (minimum -1024) and KiTS already
  look like this.
- **Rejected:** a mask-based z-score that leaves out padding. It departs from the
  `adaptation_plan.json` normalisation (no mask), and clamping gives the same effect with
  values the model saw in pretraining.
- **Open:** values above 3071 HU (metal, e.g. 10880 in one study) are left as they are.

## D20. Evaluate fine-tuned runs at both the best-val and the last checkpoint (active, 2026-11-13)
- **Fact:** glovita keeps `best.pt` (highest val AUROC over the 100 epochs) and `last.pt`.
  The val split is used only for that selection, never for training. On HECKTOR it holds
  10 cases (about 5 positives). Its AUROC moves in large steps and many epochs tie, so the
  "best" epoch is close to a random pick and optimistic on val.
- **Choice:** `nnfb-predict predict` evaluates `best` (default, results in `<run>/`) or
  `last` (results in `<run>_last/`). `run_benchmark.sh` runs both after each training
  run; inference is cheap next to training. Design table rows: T1 (best) and T1-last.
- **Why:** compares the paper's selection by val with no selection (the fixed schedule
  ends at LR 0), on small and large datasets.
- **Rejected:** overwriting one result folder with whichever checkpoint was evaluated last.
  The `checkpoint` field in metrics.json was the only trace, and `summarize` mixed them.
- **Open:** if `last` is as good as `best` on small datasets, the val cases could go back
  into train there. That ties in with repeated k-fold for small datasets (not decided).

## D21. Radiomics baseline: pyradiomics in the ROI, same probe and splits (active, 2026-11-13)
- **Choice:** `nnfb-radiomics extract <task> --features original|filtered`, then `probe`.
  - Input: the QC crops of `prepare` (`data/interim/<task>/{images,masks}/`), 1 mm
    isotropic, physical units, and the same ROI mask as the embedding poolings (F2).
    No resampling in pyradiomics.
  - Discretisation per modality: CT bin width 25 HU, PET 0.5 SUV, MR 32 bins (MR has no
    physical unit, and MRNet and LLD-MMRI are rescaled to 0-255 per series).
  - All feature classes (shape, first order, GLCM, GLRLM, GLSZM, GLDM, NGTDM).
    `original` = original image (107 features); `filtered` = plus LoG sigma 1 and 3 mm
    and the 8 wavelet decompositions (1037).
  - Classifier: the frozen-feature probe of D13 (median imputation, standardisation, L2
    logistic regression, balanced classes, C by val AUROC), same splits.
    Runs `radiomics_<features>_logreg`; design rows R1 and R2.
  - Features are cached per case as JSON under `data/processed/<task>/radiomics/<set>/`.
    Empty ROIs give no features and are imputed; inf is treated as missing.
- **Why:** a handcrafted reference tells whether the foundation-model embeddings beat what
  the ROI-based pipeline can already do. Sharing crop, mask, probe and splits makes the
  rows directly comparable.
- **Rejected:**
  - Extracting from the native-resolution images: per-dataset resampling choices, and the
    ROI would no longer match the embedding poolings.
  - Feature selection or a random forest: a different classifier would mix up the
    feature comparison with a model comparison. Can be added as another row.
- **Dependency:** pyradiomics is installed from GitHub tag `v3.1.0` (commit `6a761c4`), because
  the PyPI 3.1.0 sdist lacks `cmatrices.h` and does not build on Python 3.12. It works with
  NumPy 2.5.4. With NumPy 2, five shape features (Elongation, Flatness, the axis lengths)
  come back complex with a zero imaginary part. We keep the real part and raise if the
  imaginary part is not zero.
- **Open:**
  - Crops cut ROIs larger than 192 mm (STOIC lungs), so shape features there describe the
    truncated ROI.
  - TotalSegmentator masks are 3 mm (D18), which coarsens shape features.
  - The bin widths are common defaults, not tuned.

## D22. Radiomics redundancy: correlation filter and elastic net, fit per fold (active, 2026-11-13)
Extends D21; R1/R2 (no selection, L2) keep their meaning.
- **Choice:** two options on `nnfb-radiomics probe`, combinable:
  - `--corr-threshold t`: on each fold's train cases only, drop constant features, then,
    as in caret's `findCorrelation`, repeatedly take the most correlated pair with
    |Spearman rho| > t and drop the feature with the larger mean |rho| to the remaining
    ones. NaN get the column median before ranking. t = 0.9 for the table rows.
  - `--classifier enet`: elastic-net logistic regression (saga), with L1 share
    {0.1, 0.5, 0.9} and C chosen together on val. `fit_probe` now takes `l1_ratios`;
    `(0.0,)` is the old L2 probe.
  - Run names `radiomics_<set>[_corr<t>]_<logreg|enet>`. metrics.json records the
    number of features used, C and the L1 share. Design rows R3-R5 (filtered set).
- **Why:** radiomics features are strongly redundant: the same statistic on neighbouring
  filters, or near-duplicate texture features. 1037 correlated features against ~41
  training cases is where L2 alone suffers. Spearman, because many features are skewed
  or related monotonically but not linearly.
- **Results (HECKTOR):** filtered set: R2 0.786 → R3 0.814 (about 305 features kept) and
  R4 0.817. On the 107 original features both are worse than plain L2 (0.68-0.71 vs 0.744).
- **Rejected:**
  - Selecting features on all cases before splitting: the selection would see the test
    labels' cases. It is unsupervised, so it doesn't leak labels, but it still leaks
    test-set statistics.
  - ICC / test-retest filtering: we have no repeat scans.
  - Supervised univariate filters (e.g. top-k by AUROC): easy to overfit on ~41 cases.
- **Open:** the thresholds (0.9) and the L1 grid are common defaults, not tuned. Val
  selection on 10 cases is noisy (C ranges from 1e-4 to 10 across folds). Repeated k-fold
  for small datasets would help all probe rows.

## D23. Results in `outputs/`, result tables generated from them (active, 2026-11-17)
Supersedes the results location in D13 (`reports/results/`) and the versioning of
`metrics.json` / `predictions.csv` in git.
- **Choice:**
  - Machine outputs go to `outputs/` (git-ignored): `outputs/results/<task>/<run>/fold<k>/`
    and `outputs/logs/<task>/`. `reports/` holds only what people read (figures).
  - Result tables in `docs/progress.md` are generated blocks
    (`<!-- generated: design -->`, `<!-- generated: runs <task> -->`), rebuilt by
    `uv run nnfb-predict table --update docs/progress.md`. The design catalogue keeps
    the hand-written descriptions; the results grid next to it is generated.
- **Why:** tables typed from memory drift from the results (e.g. the R3 std, 0.018 vs
  0.017). Per-fold predictions are outputs to regenerate, not documents to version;
  `reports/` should be readable by people.
- **Rejected:** keeping results in git for history: the generated tables in the docs
  carry the numbers that matter, and git history of the docs keeps them.
- **Open:** results now exist on one disk only; back up `outputs/` if it matters.

## D24. Within-centre AUROC as the confound-free metric for multi-centre tasks (active, 2026-11-18)
Extends D9 and replaces its open item (leave-one-centre-out) for HECKTOR.
- **Choice:** for tasks with a `group` column, also report a within-group AUROC: the
  fraction of correctly ranked (positive, negative) pairs, counting only pairs from the
  same group, pooled over groups (a stratified Mann-Whitney statistic; ties count 1/2).
  It is computed per fold from the existing `predictions.csv` and the groups in
  `labels.csv`, so it applies to every past and future run without rerunning. Shown by
  `nnfb-predict table --within`, the `design-within` generated grid, and a second column in
  the `runs <task>` tables.
- **Why:** a score that depends on the group alone (`group_prior`) gets exactly 0.5, so
  the centre shortcut is removed from the metric itself. Plain AUROC stays the main metric
  (paper protocol); the within-centre one says how much of it is not the centre.
- **Rejected:**
  - AUROC per centre, averaged: on HECKTOR, MDA (30/31 positive), CHUM (7/8) and CHUV (1/4)
    have one case of a class or less in a test split, so most per-centre AUROCs are
    undefined or rest on 1-2 cases. Pair pooling uses whatever pairs exist.
  - Leave-one-centre-out (E1) on HECKTOR: same problem, held-out MDA would be 30 positives
    against 1 negative. Kept as a design for better-balanced multi-centre data.
  - LEACE concept erasure as the metric fix: it changes the features, not the evaluation,
    needs shrinkage at 41 train cases, and also removes real signal correlated with the
    centre. Parked in the backlog for centre-free features.
- **Open:** on HECKTOR a test split holds only 66-81 within-centre pairs, more than half
  from CHUP, so the metric is noisy (std 0.04-0.16).


## D25. Drop the filtered radiomics set and rows R2-R5 (active, 2026-11-18)
Supersedes the R2-R5 rows of D21 and D22; R1 (107 original-image features, L2 probe) stays.
- **Choice:** `scripts/run_probes.sh` extracts the `original` set only and fits the plain
  L2 probe (R1). R2-R5 leave the design grids (status "dropped"). The code
  (`--features filtered`, `--corr-threshold`, `--classifier enet`) stays, and past runs and
  cached features are kept; their runs still show in the per-task runs tables.
- **Why:** the backlog trigger was met. On STOIC severe, STOIC covid and all 8 LLD-MMRI
  phases, R2-R5 are at or below R1. HECKTOR was the only task where they beat R1 in plain
  AUROC (0.79-0.82 vs 0.74), but within-centre (D24) R1 is best (0.66 vs 0.58-0.63), so
  the gain was centre signal. The filtered set costs about 10x the extraction time.
- **Also dropped:** correlation filter and elastic net on the original set: never above
  R1 (HECKTOR 0.68-0.71 vs 0.744).
- **Rejected:** keeping the filtered set for the remaining tasks (RSNA, KiTS) "for
  completeness": hours of extraction for a baseline that has not helped anywhere.

## D26. HECKTOR 2022 recurrence-free survival: train + test pooled, crop on GTVp ∪ GTVn (active, 2026-11-18)
- **Choice:**
  - Pool the HECKTOR 2022 training and test sets (the test ground truth is now public):
    827 patients with an RFS endpoint, 174 relapses, 9 centres. Usual 5 x 40/10/50 splits,
    stratified on centre x event. The official split is also written
    (`splits_official.json`: train with 20% held out as val, test = the challenge test set)
    for a later train -> test view.
  - One single-channel task per modality, `hecktor2022_rfs_ct` and `hecktor2022_rfs_pet`
    (late fusion, D14). 192³ at 1 mm centred on the bounding box of GTVp ∪ GTVn; the mask
    is shared, so PET and CT crops land on the same grid.
  - The exported mask keeps 1 = GTVp, 2 = GTVn (`keep_roi_labels`), so poolings over
    GTVp, GTVn, their union or the concatenation of per-ROI means can be compared.
  - CT clamped below at -1024 HU (padding down to -16989, as in D19); PET padded with 0.
  - Target: RFS time (days) and relapse event, challenge Task 2. `label` = event, used for
    stratification only. Evaluation: Cox probe and C-index (next decision).
- **Why:**
  - Survival power depends on events: the test set alone has 78 relapses (about 31 to fit
    and 39 to test per split); pooled, 174.
  - Every case has a GTVp or a GTVn, and the union fits in 192 mm (largest 179 mm), so one
    protocol crop holds all lesions.
  - Relapse rates differ by centre (CHB 5%, USZ 37%, others 12-34%): stratification and a
    within-centre C-index are needed, as for HPV (D9, D24).
- **Rejected:**
  - Test set only: too few events.
  - Official split only: one test set, no variance across splits; kept as a second view.
  - Whole scans at 1 mm: only the planned FOV / tiling designs would use them.
  - Binarised relapse at a fixed horizon with AUROC: drops patients censored early and the
    timing. Would be needed only to fine-tune with glovita.
- **Open:**
  - About 100 training patients are probably also in the HECKTOR HPV task (curated from
    HECKTOR 2022). Harmless as long as the two tasks are never trained together.
  - 20 CHB and 36 training patients have masks but no endpoint and are left out.

## D27. Survival probe: ridge Cox and C-index; per-ROI poolings for several ROIs (active, 2026-11-18)
- **Choice:**
  - A task is a survival task when its `labels.csv` has `time` and `event`. Its probes
    (frozen features and radiomics) are ridge Cox models (scikit-survival
    `CoxPHSurvivalAnalysis`), with median imputation and standardisation as for the
    logistic probe, fit on train, penalty alpha in 10^-1..10^5 chosen by val C-index.
    Runs end in `_cox`.
  - Metric: Harrell's C-index (`cindex` in metrics.json, the challenge metric), and a
    within-centre C-index (comparable pairs from the same centre only, pooled), the
    survival version of D24. `group_prior`: risk = the centre's events per day of
    follow-up in train+val.
  - For tasks whose mask keeps several named ROIs (D26), frozen features are also pooled
    over each ROI (F5 GTVp, F6 GTVn; NaN when absent) and as the concatenation of the
    per-ROI means (F7). F2 / F3 are the union. Radiomics (R1) uses the union.
- **Why:**
  - Cox is the standard linear survival model and keeps censored patients and timing; a
    ridge penalty because features outnumber events (174 events, 320-1056 dimensions).
  - Union vs per-ROI vs concatenation is the pooling question for multi-ROI tasks: one mean
    over both lesions weighs them by volume; concatenation keeps them apart at twice the
    dimension.
- **Rejected:**
  - Elastic-net Cox (Coxnet): L1 on top did not help on radiomics (D22, D25); can be added.
  - Uno's C-index or time-dependent AUC: Harrell's is the challenge metric; censoring
    differs by centre, so Uno's could be added later.
  - Own Cox / C-index code: scikit-survival 0.28 installs with sklearn 1.9 / NumPy 2.5.
- **Open:**
  - Missing ROI (18% no GTVn, 6% no GTVp) imputed with the train median in F5-F7; an
    indicator feature could carry "no nodes", which is prognostic.
  - Per-ROI radiomics (GTVp, GTVn, concatenated) not done yet.

## D28. BraTS 2024 post-treatment glioma: GBM vs astrocytoma/oligodendroglioma, one task per sequence (active, 2026-11-18)
- **Fact:** the BraTS 2024 adult glioma release (Synapse, registration-gated, placed by hand
  on the NAS, `data/raw/BraTS_Glioma_synapse/`) has 1809 post-treatment scans of 818
  patients from 5 sites (UCSF, UCSD, Duke, Missouri, Indiana). Each scan has t1c, t1n, t2f
  and t2w, co-registered and skull-stripped on one 182 x 218 x 182 grid at 1 mm. The 1621
  training scans (731 patients) have a segmentation: 1 non-enhancing core, 2 edema (SNFH),
  3 enhancing tumour, 4 resection cavity. The 188 validation scans have none. The metadata
  xlsx (sheet `Individual Data`) gives `Site` and `Glioma type` for every scan. Patients have
  1-10 timepoints (`-100`, `-101`, ...).
- **Choice:**
  - Four tasks `brats_gbm_<t1c|t1n|t2f|t2w>`, single-channel, identical labels and splits,
    so late fusion (D14) applies.
  - Target (ASSUMPTION, BraTS is not in the paper): glioblastoma (1) vs astrocytoma or
    oligodendroglioma (0), roughly IDH-wildtype vs IDH-mutant under WHO 2021. "Glioma NOS"
    (85 patients, 76 of them from UCSF) and "Other" (14) are excluded. "glioma NOS" and
    "Glioma NOS" are the same class.
  - One scan per patient: the earliest timepoint with a segmentation (728 of 731 are
    `-100`). 632 patients remain: 384 GBM, 248 not.
  - ROI = whole tumour, labels 1+2+3 (`require_roi=True`). Pad value 0 (background).
  - `group` = site, `stratum` = site x label, as for HECKTOR (D9); within-centre AUROC (D24)
    applies. GBM share by site: Indiana 14/14, Duke 95/135, Missouri 84/116, UCSD
    111/158, UCSF 80/209.
- **Why:** BraTS ships expert 3D tumour masks for every training scan (D6), it is large, and
  it adds brain MR, which no other task covers.
- **Rejected:**
  - Keeping NOS and Other as negatives: NOS is an undetermined type, almost all from one
    site, so it would add a centre shortcut to the negative class.
  - All timepoints with patient-grouped splits: needs changes to the shared split code and a
    per-patient metric, and later timepoints of one patient are strongly correlated.
  - Tumour core (1+3) as ROI: empty in 392 of 1621 scans after resection. Including the
    cavity (4): it reflects treatment, not the tumour.
  - The validation folder: it has no segmentation.
- **Note:** the whole brain nearly fits in 192³, but the crop is centred on the tumour and
  the brain is 218 mm front to back, so up to ~20% of the brain can fall outside the crop
  (checked on 6 cases; the ROI is always fully inside). The whole-scan z-score includes the
  ~82% zero background, as with every other task (D3).
- **Open:** a brain-centred crop (whole brain in view) as an input-size variant. Whether the
  site confound dominates as on HECKTOR: read plain and within-centre AUROC together.


## D29. Covariate references: age alone, and age with centre (active, 2026-11-18)
Extends D9 (centre-only reference).
- **Choice:** `nnfb-predict covariate-baseline <task> --column age [--column group]` fits the
  frozen-feature probe (D13: L2 logistic regression, balanced classes, C on val, same splits)
  on `labels.csv` columns only. Numeric columns are used as they are (missing values get the
  train median), others are one-hot encoded. Runs `covariates_<columns>_logreg`; design rows
  `ref-age` and `ref-age+site`. `run_probes.sh` runs both when `labels.csv` has an `age`
  column. BraTS writes `age` (at the chosen scan, missing for a few patients).
- **Why:** on BraTS the whole-crop embedding is as good as the tumour ROI, and the crop shows
  most of the brain. Age is visible there (atrophy, ventricles) and differs strongly between
  GBM and IDH-mutant gliomas. The centre-only `ref` does not capture this; an age reference
  says how much of the image AUROC age alone explains. Within-centre AUROC of `ref-age+site`
  is that of age alone, since the centre term is constant within a centre.
- **Rejected:** a raw age score without fitting: the probe gives the same ranking for one
  column but also handles missing ages and several columns the same way as the other rows.
- **Open:** subtracting age from the features (or adding it to the probe) to measure
  imaging signal beyond age.

## D30. Late fusion across modalities: concatenation, mean, score stacking (active, 2026-11-18)
Implements M2-M4 of D14.
- **Choice:** `nnfb-features fuse <task>... --name <fused> --model cnn|vit|radiomics` reads the
  cached pooled features of single-modality tasks with identical `labels.json` and
  `splits.json` (checked) and writes results under `outputs/results/<fused>/`, with
  `fusion.json` naming the sources. A fused task has no data folder; its labels, splits
  and groups are read from the first source, so `group-baseline`, `covariate-baseline`,
  within-centre AUROC and the generated tables work on it.
  - M2 `concat`: embeddings concatenated, one probe.
  - M3 `mean`: mean of the embeddings (one encoder, one space), one probe. Not for
    radiomics (different statistics per modality).
  - M4 `stack`: one probe per modality (train, C on val), then a logistic regression on
    their val score logits, applied to test. Val both picks C and fits the stacker.
  - Every pooling is run; the design grid shows the ROI mean (F2), the per-task runs
    table shows all. Radiomics: `radiomics_original_fused_<concat|stack>_logreg`.
- **Why:** per-modality embeddings are what the pipeline caches (D14), so fusion is a
  probe on cached features: minutes, no GPU. One fused name per task family keeps fusion
  results next to the single-modality ones.
- **Rejected:** writing fused runs into one of the source tasks' result folders (they would
  mix with single-modality rows), and a separate data folder per fusion (duplicate labels).
- **Open:** M4's stacker is fitted on val only (64 cases on BraTS, 50 on LLD-MMRI); on small
  tasks (HECKTOR, 10 val cases) it will be noisy. M5 (learned attention) still planned.

## D31. UPENN-GBM overall survival: 1-year label plus time/event, one task per sequence (label superseded by D46, 2026-11-18)
- **Fact:** UPENN-GBM (TCIA NIfTI release on the NAS, `data/raw/UPENN_GBM/`) has pre-operative
  studies `UPENN-GBM-<n>_11` with T1, T1GD, T2 and FLAIR in the BraTS 2021 layout (240 x 240 x
  155 at 1 mm, skull-stripped), expert-corrected tumour masks for some studies and automatic
  masks for all (labels 1 necrosis, 2 edema, 4 enhancing). The survival labels are a
  QuantImage2 export placed by hand in `data/raw/GBM-UPENN-OS/`: `outcome_QI_UPENN_os.csv`
  (452 patients, `Time` in days, `Event`) and the clinical variables (age, IDH, MGMT,
  resection). **Every patient has `Event = 1`**: the file holds deceased patients only, with
  no censoring. Median survival 366 days.
- **Choice:**
  - Four tasks `upenn_os_<t1|t1gd|t2|flair>`, single-channel, identical labels and splits
    (late fusion applies, D30). All 452 patients of the outcome file, pre-operative study.
  - `label` = survived at least 365 days (226 / 226). ASSUMPTION, our binary view, so prepare,
    the AUROC probes, radiomics and the tables work unchanged. `labels.csv` also keeps `time`,
    `event` and `age` for the Cox probes (D32) and the age reference (D29).
  - ROI = whole tumour (1+2+4): the expert-corrected mask where it exists (145 patients),
    otherwise the automatic one (307). `mask_source` is recorded per case. Dice 0.94 between
    the two on a checked case.
  - Single centre: no `group`; splits stratify on the 1-year label.
- **Why:** the user's target pipeline needs survival; UPENN is the largest cohort we have
  with masks and survival, and pre-operative scans are the right input for prognosis.
- **Rejected:** automatic masks for all (one source, but worse where an expert mask exists);
  waiting for a survival-only pipeline before preparing (the crops do not depend on it).
- **Open:** without censoring the cohort leaves out patients still alive, so long survivors
  are under-represented. The user mentioned 416 studies; the file has 452 (all used).

## D32. Cox probes with Harrell's C-index (active, 2026-11-18)
- **Choice:** `nnfb-cox probe <task> --model cnn|vit|radiomics|covariates` fits, per fold, a
  ridge Cox model (scikit-survival `CoxPHSurvivalAnalysis`) on the same cached features and
  splits as the AUROC probes: median imputation, standardisation on train, ridge alpha from
  1e-1 to 1e5 chosen by val C-index (as C is for the logistic probe). Test metric: Harrell's
  C-index. Runs `<model>_frozen_<pooling>_cox`, `radiomics_original_cox`,
  `covariates_age_cox`; metrics.json holds `cindex`, predictions.csv `time, event, risk`.
  A `<!-- generated: cindex [patterns] -->` block gives the grid (rows F1-F3, R1, ref-age).
  The AUROC tables skip Cox runs. `run_probes.sh` runs the Cox probes when labels.csv has
  `time` and `event`. Dependency: scikit-survival 0.28 (adds ecos, osqp, numexpr; no version
  change to existing packages).
- **Why:** the user asked for C-index now rather than waiting for Valentin's survival code.
  Ridge Cox is the survival analogue of the L2 logistic probe, so rows stay comparable.
- **Rejected:** writing our own partial-likelihood fit (scikit-survival is the standard,
  tested one); Uno's C (no censoring on UPENN, so Harrell's C is unbiased here).
- **Open:** align with Valentin's `modeling/survival.py` when it is pushed (named
  `cox_probe.py` / `nnfb-cox` here to avoid a merge clash). Fine-tuning for survival is not
  covered (glovita trains classifiers only).

## D33. Survival-only tasks vs tasks with a binary label plus time/event (binary-label kind superseded by D46, 2026-11-19)
Merges D27 (Valentin: survival probes in `nnfb-features probe`) with D31/D32 (ours: UPENN
1-year label, `nnfb-cox`).
- **Choice:**
  - A task is *survival-only* when `labels.csv` has `time` and `event` **and** `label`
    equals `event` (HECKTOR 2022 RFS, D26). D27 applies: `nnfb-features probe`,
    `nnfb-radiomics probe`, `covariate-baseline` and `group-baseline` fit Cox models, runs
    end in `_cox`, the design grids show the C-index (`survival.is_survival`).
  - A task with `time`/`event` **and** a binary label of its own (UPENN, label = survived 1
    year, D31) stays a classification task: logistic probes, AUROC grids. Its Cox models
    come from `nnfb-cox` (D32) and show in `<!-- generated: cindex -->` grids.
  - `nnfb-cox` refuses survival-only tasks (their Cox runs already exist under the same
    names); `run_probes.sh` calls it only for the second kind.
- **Why:** both designs are wanted: the C-index alone for HECKTOR RFS, AUROC on a clinical
  horizon plus the C-index for UPENN. A rule on the data keeps every task as it is.
- **Rejected:** a flag on the task definition (fused tasks have no definition of their
  own; the labels.csv rule works for them through `processed_task`); merging `cox_probe.py`
  into `survival.py` now (same model and C-index; left for a follow-up to keep the merge
  small).
- **Open:** two Cox implementations (`survival.fit_cox_probe`, `cox_probe.fit_cox`) with
  the same pipeline and alphas; fold them into one. Fused survival-only tasks get `_logreg`
  run names from `nnfb-features fuse` although their probe is Cox.

## D34. HECKTOR 2022 recurrence-free survival: 2-year label plus time/event, PET and CT (label and cohort superseded by D46, 2026-11-19)
- **Fact:** the HECKTOR 2022 challenge release (NAS, linked as `data/raw/HECKTOR2022/`, the
  three folders Valentin set up) has NIfTI CT (HU), PET (SUV, own grid) and masks on the CT
  grid (1 GTVp, 2 GTVn) for 524 training (7 centres) + 359 test patients (CHB, MDA, USZ), the
  clinical tables for both (age, sex, HPV, tobacco, alcohol, surgery, chemo) and the
  recurrence-free survival endpoint (`Relapse`, `RFS` in days) for 488 + 339 of them.
  Censored data: 169 recurrences among the 795 endpoint patients with a GTVp. 34 patients
  have no GTVp in their mask. Overall survival is not in the release (only MDA has it, in
  the TCIA clinical file), so RFS is the survival endpoint here (user's choice).
  Valentin's `hecktor2022_rfs_<ct|pet>` (D26) covers the same release as a survival-only
  task; this one is a variant next to it (`datasets/hecktor2022_rfs2y.py`).
- **Choice:**
  - Two tasks `hecktor22_rfs_<pet|ct>`, crop centred on GTVp (as `hecktor_hpv_pet_gtvp`),
    identical labels and splits (late fusion applies, D30). The challenge's training and
    test cohorts are pooled; our own 5 x 40/10/50 splits stratify on centre x label.
  - `label` = recurrence within 2 years (`Relapse` and `RFS < 730`); 0 = recurrence-free at
    2 years (`RFS >= 730`). ASSUMPTION. Patients censored before 2 years without recurrence
    (113) have no 2-year status and are dropped from the task, the Cox probes included, so
    AUROC and C-index use one cohort. 2 years holds ~85% of recurrences (median 337 days).
  - Cases without GTVp are excluded by `prepare` (`require_roi`). Expected: 692 patients,
    134 recurrences within 2 years, 169 events.
  - `labels.csv` keeps `time`, `event`, `age`, `hpv` (NaN when unknown, 482 of 714 known),
    `group` (centre) and `cohort` (challenge train/test). New references: age + HPV
    (`ref-age+hpv`, AUROC and Cox: HPV status is the main known prognostic factor in
    oropharyngeal cancer) and centre alone in the Cox grid (`ref-site`, one-hot `group`).
- **Why:** the largest survival cohort with expert ROI masks we have, multi-centre and with
  censoring (unlike UPENN, D31); PET is the modality of our current HECKTOR task.
- **Rejected:** 1-year label (only 88 positives); 3-year label (218 patients lost);
  `Relapse` at any time as the label (depends on follow-up length, which differs by
  centre); keeping the challenge's train/test split (one split only, unseen test centres).
- **Open:** Harrell's C is used as in the challenge, but with censoring it depends on the
  follow-up distribution (Uno's C would correct it). Follow-up differs by centre (median RFS
  MDA ~6 years, CHB ~2 years): read the within-centre AUROC next to plain AUROC. GTVn and
  PET + CT fusion are left for later.

## D35. Within-centre C-index (active, 2026-11-19)
- **Choice:** Harrell's C over comparable pairs from the same `group` only, pooled over
  groups (`cox_probe.within_group_cindex`, a wrapper of D27's `survival.within_group_cindex`),
  recomputed from each `nnfb-cox` run's predictions.csv.
  Generated grid `<!-- generated: cindex-within [patterns] -->`, for tasks with a `group`.
- **Why:** the survival analogue of the within-centre AUROC (D24). On HECKTOR 2022 the centre
  alone reaches a C-index of 0.613 (D34); a risk that depends on the centre alone ties every
  within-centre pair and gets exactly 0.5, so the metric shows what the images add.
- **Rejected:** a Cox model stratified by centre (changes the model, not the metric; the
  within-centre metric applies unchanged to every existing run); averaging per-centre
  C-indices (small centres such as CHB, with 2 events, would weigh as much as MDA).

## D36. Image + covariates: two probes blended on val (active, 2026-11-19)
- **Choice:** `nnfb-features combine` / `nnfb-cox combine <task> --model ... --column ...`
  fit, per fold, the image probe and a covariate probe separately (train, hyperparameter by
  val, as before), standardise their scores (logits / Cox risks) with val statistics and sum
  them with an image weight `w` in 0, 0.1, ..., 1 chosen by val AUROC / C-index (`w` = 0 is
  the covariates alone, 1 the image alone; recorded as `blend_weight_image`). Runs
  `<image run>_plus_<columns>_<logreg|cox>`. Generated table `<!-- generated: adjusted
  <task> -->` lists each blend next to its two parts, with AUROC, C-index and (tasks with
  centres) their within-centre versions.
- **Why:** the question is whether the images add anything over age (UPENN, D31) or the
  centre (HECKTOR 2022, D34). One penalised model on [1056 image features + 1-3 covariates]
  would shrink the covariates with the same penalty as the image features, so the result
  would depend on the penalty more than on the data. A blend of two fitted probes keeps
  each part as good as alone and reports how much weight val gives the images.
- **Rejected:** concatenating covariates to the features (above); stacking with a logistic
  regression on val (M4-style): two free weights plus an intercept on 46-70 val cases;
  residualising the label on the covariates (does not carry over to the Cox model).
- **Open:** val picks both the probes' hyperparameters and `w`, so the val scores used for
  `w` are optimistic for the image probe (as in M4 stacking). `w` varies a lot between folds
  (0.1-0.9 on HECKTOR, 0.0-0.8 on UPENN): small val sets. Adding the centre does not change
  a within-centre metric (a constant per centre) unless val picks `w` = 0 (every pair then
  ties, 0.5), so read plain AUROC/C-index for `+group`.

## D37. Official train/test split as an extra task per HECKTOR 2022 task (active, 2026-11-25)
- **Choice:** `<task>_official` (registered for `hecktor22_rfs_<pet|ct>` and
  `hecktor2022_rfs_<ct|pet>`): same cases, crops and features as `<task>`, one fold only:
  the challenge's training cohort as train (80%) + val (20%, stratified on centre x label),
  its test cohort (CHB, MDA, USZ) as test. `nnfb-data prepare <task>_official` (after
  `prepare <task>`) writes its labels and `splits.json` and links the parent's `images`,
  `masks`, `features`, `radiomics` and QC crops, so nothing is recomputed. Every probe,
  reference, Cox, fusion and table command then runs on it as on any task; results go to
  `outputs/results/<task>_official/`. A one-fold cell has no std: `0.650 (n=1)`. The
  label column is `official_split` in both HECKTOR 2022 modules (the 2-year variant called
  it `cohort`).
- **Why:** our repeated 40/10/50 splits (D26, D34) pool the two cohorts and stratify on
  centre, so they cannot be compared with the challenge leaderboard (Task 2 winners about
  0.68 C-index on the test set), and they never test a centre unseen in training. The
  official test set holds two such centres (CHB, USZ) next to MDA.
- **Rejected:** a 6th entry in `splits.json` (every per-task mean would mix it with the 5
  random splits); a `--splits official` option on every probe CLI (one flag in ~10 commands,
  and the results would need their own folder anyway); the `splits_official.json` file that
  `prepare` already writes for `hecktor2022_rfs_*` (nothing reads it; kept, same content).
- **Open:** one test set gives no spread over splits; a bootstrap CI over test patients
  would be the uncertainty to report. Val is 20% of the training cohort (~90 patients for
  the 2-year variant), so hyperparameters are picked on more cases than in the repeated
  splits.

## D38. 2D natural-image baseline: DINOv2 slice by slice, pooled in the ROI (active, 2026-11-25)
- **Choice:**
  - Encoder: DINOv2 ViT-L/14 with registers (`facebook/dinov2-with-registers-large`,
    pinned revision), frozen. DINOv3 ViT-L/16 was the first choice (same size range as the
    nnFoundation ViT, better dense features) but its weights are gated and our access
    request is pending; it becomes B7.
  - Input: the QC crop (192³ at 1 mm, HU / SUV / MR units, not the z-scored array) mapped
    to [0, 1]: CT soft-tissue window W400/L40 (-160 to 240 HU), PET SUV 0-20 (HECKTOR 2022
    tumour SUVmax 10-19), MR 0.5-99.5 percentiles of the volume. ASSUMPTION. Each slice is
    resized to 336 px (24 x 24 patches, one token per 8 mm in-plane, the nnFoundation ViT
    token size), copied to 3 channels and ImageNet-normalised.
  - Features: last-layer patch tokens (CLS and registers dropped), stacked along the
    slice axis. `dinov2`: axial only, map (1024, 192, 24, 24). `dinov2_3p`: axial,
    coronal and sagittal, each averaged over blocks of 8 slices to 24³ and the three
    averaged per cell, map (1024, 24, 24, 24).
  - Pooling and probes unchanged (`pool_features`, logistic or Cox probe), so the rows
    B1-B6 compare with F1-F3 one to one. Code: `modeling/slice_features.py`,
    `nnfb-features extract --model dinov2|dinov2_3p`.
- **Why:** a strong general-purpose 2D model is the obvious baseline for a 3D medical
  foundation model: if it matches nnFoundation in the ROI, 3D pretraining on medical data
  is not what makes the features work. Slice-wise inference plus ROI pooling needs no
  training and reuses the whole pipeline. Three planes are the cheapest way to give a 2D
  model 3D context.
- **Rejected:** the CLS token per slice (a global summary of the slice, not of the ROI;
  could be a later row); neighbouring slices as RGB channels (breaks the RGB statistics
  the model was trained on; a later row if B1-B6 are close to F1-F3); upsampling slices
  more (512+ px: finer tokens, 2-3x the cost; a sweep if small ROIs such as GTVn do
  badly); fine-tuning or LoRA (not a frozen baseline).
- **Open:** one fixed window per modality (a multi-window RGB for CT could help);
  DINOv2 was trained at 518 px with patch 14 and runs here at 336 px (position embeddings
  interpolated); pooling is over the axial map at full z resolution for `dinov2`, so a ROI
  cell is 1 x 8 x 8 mm there and 8 mm³ for `dinov2_3p`.

## D39. L2-normalised patch tokens for the 2D slice encoders (active, 2026-11-26)
- **Choice:** for `dinov2` and `dinov2_3p` (D38), every pooling is also computed over the
  patch tokens scaled to unit L2 norm (`<pooling>_l2`: `mean_l2`, `roi_mean_l2`,
  `roi_margin_mean_l2`, per named ROI; not the concatenation), in the same forward pass.
  Rows B8 (B2 + L2) and B9 (B5 + L2). The probe is unchanged (median imputation,
  standardisation over train cases). `extract` re-extracts any feature file that lacks
  one of the task's poolings.
- **Why:** in a weighted mean, tokens with a large norm pull the average towards them.
  Large ViTs such as DINOv2 turn some background patch tokens into high-norm global
  "scratch" tokens (Darcet et al. 2023, "Vision Transformers Need Registers"); the
  register variant we use mostly removes them, but L2 normalisation guards against any
  that remain and makes every token count by its ROI fraction alone. Standard and cheap.
- **Rejected for now (backlog):** smoothing along z, per-slice centring, PCA whitening.
  The ROI mean already averages over many slices, so they are expected to matter less;
  they wait for B8/B9.
- **Open:** on 3 LLD-MMRI delay cases the token norms are uniform (median ~23, max ~27),
  so B8/B9 may barely differ from B2/B5. Not applied to the nnFoundation features
  (re-extraction of every task; only if B8/B9 beat B2/B5 clearly).


## D40. Curia and Curia-2: 2D radiology encoders slice by slice (active, 2026-11-26)
- **Choice:** Raidium's Curia (`raidium/curia`, arXiv:2509.06830) and Curia-2
  (`raidium/curia-2`, arXiv:2604.01987), DINOv2-trained ViT-B models on CT and MR slices,
  run through the slice pipeline of D38 as models `curia`, `curia_3p`, `curia2`,
  `curia2_3p` (rows C1-C12, same poolings as B1-B6, plus the L2 poolings of D39). Inputs
  follow the authors' `CuriaImageProcessor`: raw HU / SUV / MR values of the QC crop, no
  windowing, bicubic resize (antialiased), z-score per slice, one channel. Planes as the
  model card asks: axial PL (the LPS crops as they are), coronal IL and sagittal IP
  (superior at the top: the crops' z axis is flipped for those two planes, and the tokens
  flipped back). Last-layer patch tokens, CLS dropped (no registers). Revisions pinned in
  `weights.HUB_MODELS`.
- **Why:** a radiology 2D foundation model is the natural middle ground between the
  natural-image baseline (DINOv2, D38) and the 3D nnFoundation models: same
  slice-wise protocol, but trained on in-domain images. It tells whether the B2 > F2 gap
  on LLD-MMRI comes from 2D slicing or from DINOv2's features.
- **Slice size (ASSUMPTION):** 256 px for the 192 mm crop (0.75 mm per pixel), not the
  processor's 512 px. Curia was trained on whole slices, typically 512 px at ~0.7 mm, so
  256 px keeps the pixel size it saw, while 512 px would zoom in 2.7x. With 16 px patches
  that is 16 x 16 tokens of 12 mm; the 3-plane maps are 16³.
- **Rejected for now:** the task heads shipped with Curia (fixed label sets); fine-tuning;
  512 px (backlog, if C2 lags B2).
- **Open:** PET is outside Curia's training domain (CT, MR); on HECKTOR it is used as is.
  The weights are gated (automatic approval): accept the terms on the model page and log
  in (`hf auth login`) on the host before the first extraction. Patch size and registers
  are read from the config at load time (checked: slice size must be a multiple of the
  patch). Downloaded configs (2026-11-26): both are plain `Dinov2Model` ViT-B/16, 768
  channels, 1 input channel, no registers. Curia-2's processor also clips below -1000
  (`clip_below_air`, after the resize, before the z-score); `curia2*` does the same.

## D41. KiTS23 kidney tumour malignancy task (`kits_malignant`) (active, 2026-11-26)
- **Choice:** KiTS23 CT (489 training cases), label = KiTS23 `malignant` (pathology
  report): 439 malignant, 43 benign; the 7 cases without the field are left out. ROI = the
  expert tumour segmentation (label 2), cysts (label 3) and kidney (label 1) excluded; crop
  centred on the tumour union (several tumours in one patient form one ROI). Same 1 mm,
  192³ crops, splits and probes as every task; no centre column (KiTS23 metadata has none).
  Segmentations come from the same pinned Hugging Face mirror as the images.
- **Why:** it is Curia's "kidney lesion malignancy" task (CuriaBench / Curia-2 O1), so it
  gives a published reference point for the Curia pipeline (D40), and it is our first CT
  task with an expert ROI. The data overlaps with `kits_liver`, so the images are shared.
- **Rejected:** tumour + cyst as the ROI (malignancy is a property of the tumour; cysts are
  a separate label); per-tumour samples (labels are per patient).
- **Open:** CuriaBench's own train/val/test split for this task (gated dataset, separate
  access) could be added as `kits_malignant_curia`, one fold like the `_official` tasks
  (D37), for a like-for-like comparison. CuriaBench appears to use one 2D slice per case
  (an image and a mask per row), so even with their split our 3D crops are not the same
  input. Strong imbalance (9 % benign): AUROC is still fine, but each test fold has only
  ~21 benign cases.

## D42. Curia / Curia-2 at 512 px (active, 2026-11-26)
- **Choice:** models `curia_512` and `curia2_512`: as `curia` / `curia2` (D40), axial
  slices only, resized to 512 px (the processor's `crop_size`) instead of 256 px: 0.375 mm
  per pixel on the 192 mm crop, 32 x 32 tokens of 6 mm, map (768, 192, 32, 32). Rows
  C13-C15 (Curia) and C16-C18 (Curia-2), same poolings. D40's 256 px default stays.
- **Why:** on LLD-MMRI (7 phases) Curia is below DINOv2 and Curia-2 below Curia, against
  the Curia-2 paper's ranking. Curia-2 ends its pre-training at 512 px, and the 12 mm
  tokens at 256 px are coarse next to small liver lesions (DINOv2: 8 mm). 512 px tests
  both: finer ROI pooling and the model's final training size. The cost: the 192 mm crop
  is zoomed ~2x relative to Curia's whole-slice training views.
- **Rejected for now:** 3 planes at 512 px (the axial runs decide whether it is worth it).
- **Open:** if 512 px helps, it is unclear whether through finer tokens or the input size;
  the pooling-grid check (backlog, D38) would separate the two.

## D43. TotalSegmentator organ recognition: scan layout, per-organ samples, multi-class probe (active, 2026-11-26)
- **Choice:** tasks `totalseg_ct_organs` (TotalSegmentator CT v2.0.1, 1228 scans, 98
  classes) and `totalseg_mri_organs` (MRI v2.0.0, 616 scans, 50 classes), plus their
  `_official` variants (D37), as Curia-2's organ-recognition tasks A1/A2: a sample is one
  (scan, organ) pair, `case_id = <scan>__<organ>`, label = the organ's class. Probe-only.
  - **Store scans, crop at extract time.** `prepare` writes per scan one z-scored 1 mm image
    (LPS identity) and one uint8 label map merged from `segmentations/*.nii.gz` (ids =
    sorted names of the structure set most scans have, + 1; a scan with another set
    fails; overlapping voxels go to the first name, and the scan's total (native grid) is
    repeated on its `organs.csv` rows as `overlap_voxels`). `nnfb-features extract` cuts each organ's 192³ crop from the b2nd in
    memory, centred on the organ's bounding-box centre, padded with the scan's z-scored pad
    value (CT -1024 HU, MRI 0), and pools `mean` / `roi_mean` / `roi_margin_mean` on the
    organ's binary mask, plus `roi_inside` (fraction of the organ inside the crop).
  - **Classes.** CT: the 97 TotalSegmentator v1 names also in v2, plus v2's `heart` (v1's
    five heart structures and `pulmonary_artery` merged into it) = 98 (ASSUMPTION: Curia-2
    lists no class set; v1's `face` is not v2's `skull` and is left out). MRI: all 50. The
    label map keeps every structure; the class set only selects samples. Organs below
    `MIN_ORGAN_MM3` = 1000 mm³ in the 1 mm map are not samples; a class with no sample is
    dropped and listed in `dataset.json`. No cap per class.
  - **Splits** are drawn on scans (5 repeated 40/10/50, unstratified): all samples of a scan
    share a split. Official: meta.csv's `split` by scan; CT has its own val, MRI gets 20% of
    its train scans as val.
  - **Probe:** multinomial logistic regression, balanced class weights, C on val balanced
    accuracy. Headline metric: balanced accuracy; also accuracy and macro one-vs-rest AUROC
    over the classes present in test. `<!-- generated: multiclass -->` tables; organ tasks
    are left out of `design` / `runs` blocks.
  - Fine-tuning, radiomics, fusion, covariate / group / Cox references and within-centre
    metrics refuse organ tasks with a clear error.
- **Why:** both datasets ship expert masks for every structure, so they test our ROI-pooling
  choices (whole crop vs organ vs organ + 10 mm) on ~100 ROI types at once, cheaply.
  Storing 192³ crops per sample would be about 3 TB; whole scans are about 100 GB and the
  crop size or field of view can change without preparing again.
- **Rejected:** sliding-window whole-scan features pooled per organ (changes the context
  relative to the crop protocol; windows not centred on the organ); per-sample symlinked
  images (glovita would centre-crop the scan, not the organ); reusing `group` for the scan
  (would break group-baseline and the within-centre metrics); val AUROC for model selection
  (undefined when val lacks a class).
- **Open:** whether TotalSegmentator scans are in nnFoundation's self-supervised
  pretraining set (Human Radiome); if so, features have seen these images, though without
  labels. Probe fitting on ~45k CT samples x 1056 dims x 98 classes may be slow; a cap per
  class would then be the first lever.

## D44. Organ tasks: 2D slice encoders and radiomics on physical-unit organ crops (active, 2026-12-01)
Supersedes the radiomics refusal of D43 (and the 2D slice encoders' refusal on organ tasks);
the rest of D43 stands.
- **Choice:** the 2D slice encoders (DINOv2, Curia, Curia-2; B and C rows, D38-D42) and the
  radiomics baseline (R1) run on the organ tasks (D43). Both need intensities in physical
  units (CT windows, fixed radiomics bin width), while organ tasks store only z-scored whole
  scans. The organ's 192³ crop is cut in memory as for the 3D encoders and mapped back with
  the scan's `scans.csv` statistics, `z * std + mean`, padded with the task's `pad_value`
  (CT -1024 HU, MR 0) outside the scan (`features.organ_crop_units`). Only pooled features
  (`features/<model>/`) and radiomics values (`radiomics/original/`) are written.
  - **Slice encoders:** same poolings as on other tasks (plain and `_l2`, D39) plus
    `roi_inside`, on the organ mask of the crop.
  - **Radiomics:** 107 original features in the organ mask of the same 192³ crop at 1 mm, so
    an organ larger than the crop is truncated for every method alike. One worker job per
    scan reads the scan lazily and writes one JSON per sample.
  - **Probe:** the multinomial organ probe (D43); radiomics `--corr-threshold` is allowed,
    `--classifier enet` is refused (the organ probe has no elastic net).
  - `<!-- generated: multiclass -->` blocks show R1, B and C rows when they have results;
    F1-F3 are always shown.
- **Why:** organ recognition has the same comparison rows as the other tasks, at no disk
  cost: the inverse z-score is exact up to float32 rounding (well below 1e-3 HU).
- **Rejected:** storing the scans again in HU / MR units (another ~183 GB); storing organ
  crops (~3 TB); radiomics on the whole organ in the full scan (would differ from the crop
  every encoder sees when the organ is larger than 192 mm).
- **Open:** run time on CT (~71k samples): ~0.3-0.7 s per sample per slice encoder, so
  7-14 h per model; radiomics hours on CPU. A cap per class (backlog) is the lever if needed.

## D45. CT-FM: a second 3D foundation model as a frozen encoder (active, 2026-12-01)
- **Choice:** models `ctfm` and `ctfm_native`: CT-FM (Pai et al., arXiv:2501.09001; MONAI
  `SegResEncoder`, 77.8M parameters, SimCLR-style intra-sample contrastive pre-training on
  148k CT scans), weights `project-lighter/ct_fm_feature_extractor@527b0d1c` (Apache-2.0,
  not gated), loaded with MONAI and `strict=True` (code `modeling/ctfm.py`). Probe-only,
  float32, last-stage map (512 channels, stride 16) pooled as F1-F3 (and per named ROI).
  Rows G1-G3 (`ctfm`) and G4-G6 (`ctfm_native`), one value per cell.
  - **Inputs** from the QC crops in physical units, mapped to [0, 1]: CT clip
    [-1024, 2048] HU (CT-FM's own `ScaleIntensityRange`), PET SUV [0, 20], MR per-volume
    0.5-99.5 percentiles over the whole crop, padding included, as for the 2D encoders (PET
    and MR are out of domain; ASSUMPTION). No reorientation: our
    (z, y, x) LPS arrays are CT-FM's SPL axis order. No `CropForeground`: fixed crops, as
    for every model.
  - `ctfm`: the 192³ crop at 1 mm, map (512, 12, 12, 12).
  - `ctfm_native`: CT-FM's pre-training patch, 24 x 128 x 128 voxels of 3 x 1 x 1 mm: the
    central 72 x 128 x 128 mm of the crop (the window is applied to the whole crop first),
    z averaged over blocks of 3 slices, map (512, 2, 8, 8). ROI poolings use the 1 mm mask
    of the same region; an ROI outside the slab falls back to the whole view's mean. The
    ROI + 10 mm is dilated on the whole 192³ mask, then cut to the view, so ROI voxels just
    outside the slab still count with their margin.
    ASSUMPTION: z cell boundaries of the 2-cell z axis are approximate (24 -> 2 with
    stride-2 padding).
- **Why:** a second 3D radiology foundation model, from a different pre-training recipe
  (contrastive, not MAE) and data, to tell what in our results is nnFoundation and what is
  any 3D encoder. The native variant separates "CT-FM is weaker" from "CT-FM sees a
  field of view and slice thickness it was not trained on".
- **Rejected:** `lighter_zoo` as a dependency (pulls in jupyter; the checkpoint is plain
  MONAI `SegResEncoder` weights, all 161 tensors match by name and shape); resampling the
  original scans to 3 mm for the native view (needs the raw scans; the crop is already
  centred on the ROI); sliding-window aggregation over the 192³ crop for the native
  variant (one forward pass per sample, as for every model); fine-tuning (glovita cannot
  load it).
- **Organ tasks** (D43, D44): the organ's 192³ crop in physical units
  (`organ_crop_units`, as for the 2D slice encoders), then the same window, view and
  poolings, plus `roi_inside` (fraction of the organ inside the 192³ crop, as for every
  encoder). Rows G1-G6 in the `multiclass` blocks.
- **Open:** whether the 72 mm slab loses too much context for large ROIs (lungs, liver). Where each
  cell looks: on a random-init `SegResEncoder`, input gradients put output cell j's centre
  near voxel 16j (stride-2 convs, kernel 3, padding 1), about half a cell (~8 mm) off the
  [16j, 16j + 16) block that `cell_weights` assumes; in `ctfm_native` both z cells see most
  of the slab, so ROI weighting along z is close to uninformative there. Likely the same
  for the nnFoundation CNN; a check with the real weights would settle both. The
  checkpoint's `config.json` sets only the 4 shape arguments, so activation, norm and kernel
  size are MONAI's defaults; strict loading cannot check those (no parameters). The host
  smoke test compares a few feature maps with `lighter_zoo`'s own loader once.
- **Checked (2026-12-02):** one HECKTOR HPV case through `lighter_zoo`'s loader gives the
  same map as ours (max abs difference 0.0), so the MONAI defaults are CT-FM's. Extraction is
  CPU-bound: 1.9-2.3 samples/s (`ctfm`), 2.15-2.9 (`ctfm_native`) on the organ crops.
  Results in `progress.md` (log 2026-12-02): below the nnFoundation ViT on most tasks; the
  native slab is not better than the 192³ crop. The slab question above stays open.

## D46. Survival tasks report the C-index only: UPENN OS and HECKTOR22 RFS become survival-only (active, 2026-12-10)
Supersedes the binary labels of D31 (UPENN, survived 1 year) and D34 (HECKTOR22, recurrence
within 2 years), and the second kind of task in D33 (binary label plus time/event).
- **Choice:**
  - Every survival task is survival-only (D27, D33): `label` = `event`, every probe is a
    ridge Cox model (runs `_cox`), and every table shows the C-index (plus the within-centre
    C-index, D35, where there are centres). No AUROC on a clinical horizon any more.
  - `upenn_os_*`: `label` = `event` (1 for all: no censoring, D31). The splits stratify on
    `stratum` = survived 1 year, the former label, so they are **unchanged** (checked: same
    5 splits) and the earlier `nnfb-cox` results stay valid.
  - `hecktor22_rfs_*`: `label` = `event` (`Relapse`), `stratum` = centre x event. The
    2-year landmark filter is dropped: patients censored before 2 years are **kept** (it
    was there only to define the binary label, and it biases a survival cohort). Expected
    ~795 patients with a GTVp (was 692), so the crops of the newly included patients, the
    splits and every result are new. Still differs from `hecktor2022_rfs_*` (D26) by the
    crop (GTVp vs GTVp ∪ GTVn), the GTVp requirement and its `age` / `hpv` covariates
    (user's choice: keep both).
  - Late fusion (`nnfb-features fuse`) on survival tasks: concat and mean fit the Cox
    probe (`probe_folds` already did), runs are named `..._cox` (D33's open item), and M4
    stacks the per-modality Cox risks with a Cox model fitted on val (ridge alpha 1, on
    val-standardised risks; `cox_probe.stack_cox_risks`), the survival analogue of the
    logistic stacker.
  - Image + covariate blends: `nnfb-cox combine` (D36); `nnfb-features combine` refuses
    survival tasks. `run_probes.sh` adds the centre-only Cox reference (`ref-site`,
    `covariates_group_cox`) on survival-only tasks with centres.
  - Tables: the within-centre C-index reads Cox runs from either command (`score` or
    `risk` column, `predict.risk_column`) and skips the old AUROC runs that stay in
    `outputs/results/`; the `adjusted` block shows only C-index columns on survival-only
    tasks.
- **Why:** the user wants one metric for survival everywhere. A horizon label throws away
  the time to event, needs a cohort cut (D34) and is not what the challenge or the
  survival literature reports.
- **Rejected:** keeping the binary tasks and only hiding their AUROC blocks (fused tasks
  would still have no C-index, and two task kinds would stay in the code); keeping
  HECKTOR22's 2-year cohort for comparability with its old results (the cut only made sense
  for the binary label); retiring `hecktor22_rfs_*` in favour of `hecktor2022_rfs_*`.
- **Open:** the two Cox implementations of D33 (`survival.fit_cox_probe`,
  `cox_probe.fit_cox`) are still both in use (probes vs `nnfb-cox` combine and stacking).
  Old `_logreg` AUROC results of these tasks stay on disk but leave the docs. UPENN's
  C-index has no censoring (D31's open point still applies).

## D47. FOMO25: a brain-MRI foundation model as a frozen encoder, four feature types (active, 2026-12-16)
- **Choice:** eight probe-only models from FOMO25 (team FOMO2JOMO, Gordaliza, Banus et al.,
  arXiv:2601.13166; `jbanusco/fomo25` release v1.0.1), a multi-modal U-Net VAE pre-trained
  on FOMO-60K (~60k skull-stripped brain MRI scans, masked and cross-sequence
  reconstruction, 64³ patches, bf16-mixed). Code `modeling/fomo25.py` (specs, inputs) and
  `modeling/fomo25_net.py` (network). Four feature types x two inputs, rows H1-H24, one
  value per cell:
  - `fomo25` / `_native` (H1-H6): the encoder's last stage, 512 channels at stride 16, the
    analogue of the other 3D models.
  - `fomo25_shared` / `_native` (H7-H12): `mu_shared`, 256 channels, the code pre-training
    pulls together across two sequences of a session (anatomy, pathology).
  - `fomo25_modality` / `_native` (H13-H18): `mu_modality`, 256 channels, the contrast code.
    A control: on a single-sequence task it should carry little.
  - `fomo25_latent` / `_native` (H19-H24): `[mu_shared, mu_modality]`, 512 channels, what
    the decoder rebuilds each sequence from.
  - The `mu` heads as upstream (`mmunetvae.py`): the 5 stage outputs average-pooled to the
    bottleneck grid, concatenated in stage order (992 channels), 1x1 conv to 256. Means,
    never sampled. The grid is the bottleneck's, so the poolings are the same as F1-F3.
- **Inputs:** the QC crop in MR units (organ tasks: the physical-unit organ crop, D44),
  scaled as in pre-training (yucca): foreground = voxels above the volume minimum, clipped at
  the foreground 99th percentile, then `(x - min) / (p99 - min)` with background 0.
  ASSUMPTION: the min-max runs from the volume minimum, not the foreground minimum; for our
  crops (padding = volume minimum or 0) the two differ by at most the foreground's lowest
  intensity. "Above the minimum" allows 1e-5 of the intensity range: organ crops mapped back
  from z-scores (`organ_crop_units`) bring the in-scan background back a float32 round-off
  away from the exact pad value, which would otherwise count the padding as foreground and
  shift the 99th percentile (~9% on a synthetic scan). NaN voxels count as background.
  The (z, y, x) LPS crop is fed as (x, y, z) RAS (transpose, flip x and y), and
  the map comes back to (z, y, x) LPS, so poolings use our masks unchanged. No resampling
  (crops are 1 mm), no skull-stripping (BraTS and UPENN crops are skull-stripped already).
  - 192³ crop: map (C, 12, 12, 12).
  - `_native`: the central 64³ (the pre-training patch), normalised on the whole crop first,
    map (C, 4, 4, 4). ROI poolings use the mask of the same 64³; the ROI + 10 mm is dilated on
    the whole crop, then cut (as `ctfm_native`, D45). ASSUMPTION: 64 mm still covers most of
    a glioma; larger ROIs are cut, which is part of the comparison.
- **Weights:** a GitHub release asset has no revision pinning, so `weights.RELEASE_MODELS`
  pins the file by sha256 (`15263929…`, the release API's digest). `get_release_model`
  downloads to a temporary file of its own (the 8 models may start in parallel) and renames
  it only once the checksum matches (a mismatch
  deletes it and raises; a local copy with the wrong checksum is downloaded again). The
  Lightning checkpoint (227 MB, mostly optimiser state) is read with
  `torch.load(weights_only=True)`; the 40 encoder and 4 `mu` head tensors load strictly,
  the decoder and log-variance heads are ignored. bf16 autocast on CUDA, float32 on CPU.
  The authors cleared the use of the model for this benchmark (the repo has no LICENSE
  file; its `pyproject.toml` says MIT).
- **MR tasks only:** `extract` refuses CT and PET tasks (the encoder only saw MRI) before
  writing anything. Brain tasks (BraTS, UPENN) are in domain; LLD-MMRI and the MRI organ
  task test it out of domain.
- **Why:** the first MRI-specific encoder in the benchmark: does an in-domain MRI model beat
  the nnFoundation ViT on brain MRI? The bottleneck is the like-for-like comparison; the
  latent codes are what pre-training actually shaped (the raw bottleneck has no loss of its
  own), and `mu_*` carry 1-8 mm information from the earlier stages. `mu_modality` tests
  whether the disentanglement happened. The native view tests the field of view:
  InstanceNorm has no running statistics, so a 192³ crop with much background is a
  different statistic from pre-training.
- **Rejected:** the upstream package as a dependency (`fomo-code`: yucca, nnunetv2,
  lightning, wandb, `numpy<2`); one pass writing all four feature types (would need a
  multi-output extract loop; a pass is 0.1-0.3 s); the decoder, the log-variances and the
  raw 992-channel concatenation; tiling over the 192³ crop; fine-tuning (glovita cannot
  load it); CT and PET tasks.
- **Open:** 16 mm cells are coarse for small ROIs (tiling is a follow-up).
- **Checked (2026-12-17):** host smoke test on lxbelwahoo with the real weights, 3 BraTS
  (T1c) and 3 LLD-MMRI (T2) cases, all 8 models: map shapes as specified, all finite;
  `to_ras` of each QC crop equals nibabel's canonical RAS array of the same NIfTI (the
  orientation FOMO25's preprocessing uses). ~90 ms per 192³ forward, ~3 ms per 64³ (H100,
  bf16), peak GPU memory 1.8 GB. Feature spread by type: `mu_shared` std ~1.2-1.35, latent
  ~0.85-0.96, `mu_modality` ~0.17, bottleneck ~0.11-0.14 (0.09 native).
- **Checked (2026-12-17), pre-training patch:** the checkpoint's own `hyper_parameters.config`
  says `patch_size (64, 64, 64)`, so `_native` = 64³ stands. Upstream disagrees with itself:
  `run_pretraining.sh` and `pretrain.py` use 64, the README's example commands use 96; the
  checkpoint settles it. Same config: `mmunetvae`, 100 epochs, `mask_ratio` 0.2,
  `mask_patch_size` 4, `augmentation_preset` none, bf16-mixed, batch 4, AdamW 1e-4. It also
  records `train_dataset_size` 10,068 (val 1,119): one epoch is ~10k samples, not ~60k
  scans; what a sample is (scan or session pair) is not recorded.

## D48. Light per-task fine-tuning of the slice encoders: AnyMC3D recipe (active, 2026-11-26; numbered D43 on `valentin/dev`, renumbered D48 when
merging main, whose D43 is the organ tasks)
- **Choice:** `nnfb-slicetune train <task> --model dinov2|curia|curia2 --pooling ...`
  (`modeling/slice_finetune.py`). A reimplementation of AnyMC3D (Liu et al., CVPR 2026,
  arXiv 2512.12887), per task and per fold, on the same QC crops, slice preprocessing
  (D38, D40), folds and results format as the frozen probes:
  - **Backbone:** frozen, with LoRA rank 8 / alpha 16 on the patch embedding and every
    attention projection (`q/k/v/o_proj`; 1.6M trainable for DINOv2 ViT-L), gradient
    checkpointing on.
  - **Pooling:** one learned task query, then a linear head:
    - `cls_attention`: attention over the slices' CLS tokens, as published.
    - `roi_attention`: attention over the patch tokens inside the ROI, each logit
      offset by log(ROI fraction of the token). With a constant query this is exactly
      the frozen ROI mean (B2), so the rung isolates what the learned pooling and LoRA
      add.
  - **Training:** focal loss (gamma 2, alpha 0.25), AdamW (LoRA 1e-4 / wd 1e-5; query
    and head 1e-3 / 1e-4), cosine schedule, 2 cases per step, 50 epochs. The epoch with
    the best val AUROC is kept, then the test cases are scored. Settings from the paper's
    appendix and the AaronC-BME/AnyMC3D reproduction.
  - **K random slices per training step** (`--slices`, default 16): among all slices
    (`cls_attention`) or the ROI slices (`roi_attention`). About 10x less compute than
    192 slices, and an augmentation. Validation and test use every (ROI) slice; both
    poolings take any number of slices.
  - `--no-lora` trains the query and head only (frozen features). (Flag renamed
    `--head-only` on 2026-11-26: "no LoRA" read as full fine-tuning.)
  - Rows L1-L9: {DINOv2, Curia, Curia-2} x {LoRA + CLS attention, LoRA + ROI
    attention, head-only ROI attention}, all at K = 16. Runs
    `<model>_<lora|head>_<pooling>_k16`; checkpoints in
    `models/finetuned/<task>/slice_finetune/<run>/<fold>/`.
- **Why:** "light" fine-tuning means per task only (no self-supervision, no pooling of
  tasks; those go to a separate repo, `docs/adapter_repo_notes.md`). AnyMC3D is the
  published recipe for exactly this setting, and finds adapted DINOv3 / DINOv2 level with
  medical foundation models. For nnFoundation, the paper's own recipe is T1 (glovita full
  fine-tuning, D1); nothing new.
- **Reimplemented, not copied:** the reproduction repo has no licence, so we use it only
  as a reference.
- **Deviations from AnyMC3D:**
  - HF DINOv2 with registers (theirs: torch.hub, no registers).
  - Our 192 mm crops around the ROI instead of organ crops.
  - K-slice training by default (AnyMC3D: all slices; available with `--slices 0`).
  - No 3D augmentation yet (they use nnU-Net-style augmentations).
  - Our intensity windows (one CT window, not their three-window RGB).
- **Rejected for now:** full fine-tuning of DINOv2 (MST); more likely to overfit with
  ~200 train cases. Survival tasks (focal loss only; a Cox loss later).
- **Open:**
  - Speed per epoch on the host.
  - Whether K = 16 loses against all slices (L1 with `--slices 0`).
  - Augmentation.
  - Curia's own recipe is a frozen backbone with an attention head, which is the
    head-only rung (L6, L9) rather than LoRA.

## D49. DINOv2 ViT-B as a size-matched baseline for Curia / Curia-2 (active, 2026-12-22)
- **Choice:** add DINOv2 ViT-B/14 with registers (`facebook/dinov2-with-registers-base`,
  pinned revision, not gated) as `dinov2_base` (axial) and `dinov2_base_3p` (3 planes),
  rows B10-B15. Everything else as the ViT-L DINOv2 (D38): 224 px slices, ImageNet
  normalisation, same windows, poolings and probes. Run on every task with whole-crop and
  ROI probes, like the other 2D encoders (next step 20).
- **Why:** with every task covered (2026-12-20), the ViT-L DINOv2 is level with Curia and
  Curia-2 on MRI and behind them on CT / PET. But Curia and Curia-2 are ViT-B (768-dim
  features) and our DINOv2 is ViT-L (1024). The ViT-B separates the two effects: radiology
  pre-training (Curia vs DINOv2 ViT-B) and model size (DINOv2 ViT-B vs ViT-L).
- **Rejected:** replacing the ViT-L (its results stay, as the stronger natural-image
  baseline).
- **Open:** whether DINOv2 ViT-B stays ahead of Curia on MRI. If it does, radiology
  pre-training does not help MRI at this size.

## D50. One design per model for the cross-model comparison (active, 2026-12-23)
- **Choice:** each model is compared at one fixed design: ROI mean pooling (F2, R1, B5,
  B14, C5, C11, G2, H20) with 3 planes for the 2D encoders (DINOv2 ViT-L / ViT-B, Curia,
  Curia-2), the 192³ crop for CT-FM and the [mu_shared, mu_modality] latent for FOMO25.
  The same models at whole-crop pooling (F1, B4, B13, C4, C10, G1, H19) make a second
  table. Both are generated blocks (`<!-- generated: models roi|whole -->`, tasks x models).
- **Why:** picked on validation over the 23 tasks with 5 splits (2026-12-22/23): 3 planes +
  ROI has the best mean validation rank for every 2D encoder (DINOv2 ViT-B: best on 13 of
  23, mean gap to the best 0.005), ROI for the nnFoundation ViT. For CT-FM validation picks
  the whole crop but ranks it poorly on test; for FOMO25 validation does not separate the
  24 designs. ROI is taken for both, as for the others, so the ROI table compares one
  pooling everywhere. The whole-crop table shows how much of each model's score depends
  on the ROI.
- **Rejected:** the best design per task (picked on test, optimistic); per-model designs
  picked by validation alone (CT-FM's would mix poolings across models).
- **Open:** the nnFoundation CNN is best at ROI + 10 mm on validation (F3, mean rank 1.83
  vs 2.04 for F2); kept at F2 for one pooling everywhere.

## D51. Computation time of every frozen model on one task (active, 2026-12-23)
- **Choice:** `nnfb-features time <task>` runs `extract`'s own steps (`load_encoder`,
  `sample_input`, `sample_feature_map`, `pool_features`) on the first 5 + 50 cases of
  `brats_gbm_t1c`, one sample after the other on one GPU, the first 5 left out. Per model:
  seconds per case split into load / forward / pool (CUDA synchronised at each boundary),
  cases/s, encoder load time, peak GPU memory, feature-map shape. Radiomics is timed in one
  CPU process. Results in `outputs/timing/<task>/<model>.json`, table
  `<!-- generated: timing <task> -->`. Models: one of each family and view
  (`timing.TIMED_MODELS`: the 2D encoders axial and 3 planes, CT-FM and FOMO25 latent on
  the 192³ crop and their native patch).
- **Why:** `brats_gbm_t1c` is MR, so every model runs on it (FOMO25 is MR-only), with the
  standard 192³ crop and a real ROI; every non-organ task has the same input size, so one
  task is enough. Timing `extract`'s own functions measures the path the benchmark uses.
  One process on an idle GPU gives per-model cost, not throughput under sharing.
- **Rejected:** organ tasks (the in-memory organ crop dominates; time them as throughput
  if needed); timing from `extract` logs (they mix disk caching and sharded processes);
  batching (extract runs batch 1).
- **Open:** probe fitting is not timed (seconds, the same for every model).
