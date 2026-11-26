# Design notes: a medical adapter for 2D foundation models (separate repo)

Notes for a new repo that would adapt DINOv2 (later DINOv3, Curia) to CT / MR / PET, so
that its frozen features work better on unseen medical tasks. Written on 2026-11-26 from
the discussion in this repo. Background and sources are in `docs/literature.md`. This
repo (nnfoundation-bench) stays the evaluation testbed: frozen ROI-mean probes on fixed
splits (rows B2, C2, F2).

## Goal and evaluation

- **Goal:** one adapter (LoRA, about 6% of the encoder) that improves the frozen features
  on medical tasks it has never seen.
- **Evaluation protocol:** leave one dataset out. Train the adapter on every dataset except
  X, then run nnfoundation-bench's frozen probes on X with the adapted encoder. The splits,
  probes and metrics are unchanged, so the result is a new row next to B2.
- **Leakage:** patients are shared across tasks: LLD-MMRI phases, STOIC covid/severe,
  HECKTOR CT/PET and HPV/2022, KiTS liver/malignant, BraTS and UPENN sequences. An adapter
  that sees a dataset's images (even unlabelled) is transductive on it. Headline numbers
  are leave-one-dataset-out. An "all images" adapter may be reported separately, labelled
  transductive.
- **Optional in-domain view:** one patient-level split per dataset, shared by all its
  tasks; adapter trained on the train parts and evaluated on that single fold, like the
  `_official` tasks (D37).

## Step 1: self-supervised adaptation (ExPLoRA-style)

**Recipe** (Khanna et al., ICML 2025):
- DINOv2 self-distillation (DINO + iBOT losses) continued from the pretrained weights.
- **Student:** the last block fully unfrozen; LoRA (rank 32-64) on Q and V of every other
  block; every norm trainable.
- **Teacher:** an EMA of the student. Both start from the same DINOv2 weights; LoRA's B
  is zero, so student = teacher = DINOv2 at step 0. Only the trainable parts differ, so
  the EMA runs over them (equal to an EMA of the merged weights). Momentum about
  0.994 -> 1.0 (cosine).
- **Heads:** the DINO / iBOT heads are not in the public checkpoints. Initialise them from
  scratch, train them, discard them afterwards.
- **Budget reference:** about 100 GPU hours (ViT-L, effective batch 1024, up to 200k
  iterations).

**Data:** labels are not needed, so every volume counts:
- Unused volumes already on our NAS: all BraTS scans (1,809), the full HECKTOR 2022
  cohort, MRNet's three planes, RSNA cervical spine (2,019 CT), every LLD-MMRI phase.
- Public sets: TotalSegmentator, AMOS, TCIA (including PET/CT), CT-RATE, MSD.
- About 200 slices per volume, so 10k volumes give about 2M slices (MedDINOv3: 3.9M).
- **Sampling:** adjacent slices are nearly identical, so sample sparsely along z, or take
  random slabs in the three planes.
- **Foreground filter:** keep crops with at least about 30% foreground. Curia-2's ViT-B
  collapsed without such a filter.

**Intensities:** decide per modality. Fixed CT windows (possibly several), PET SUV 0-20,
MR percentiles, as in this repo's D38. Or Curia's per-slice z-score. Apply the same
choice at evaluation.

## Step 2 (optional): supervised multi-task adaptation on top

- Starts from the step-1 adapter: a shared LoRA, one head per task (Ark / UMedPT style),
  leave one dataset out.
- **Classification heads:** attention pooling over the ROI tokens of K slices + linear.
  Binary cross-entropy (or focal loss); Cox partial likelihood for survival tasks, or
  classification only at first.
- **Segmentation heads (dense supervision):** our probes average patch tokens in the ROI,
  and a segmentation loss supervises every token, while a classification loss barely
  shapes them. Light decoder per dataset: a linear / 1x1 conv on the tokens, or a small
  upsampling head.
- **Masks:**
  - Expert: HECKTOR GTVp / GTVn, KiTS kidney / tumour / cyst, LLD-MMRI lesions, BraTS
    subregions, UPENN.
  - TotalSegmentator: STOIC lungs, RSNA vertebrae, KiTS liver.
  - Public: TotalSegmentator, AMOS, MSD, LiTS.
  - Evidence: AnyMC3D's auxiliary segmentation loss raised PDAC AUC 0.962 -> 0.973.
- **Sampling:** temperature sampling over tasks. Count multi-sequence datasets once per
  patient.
- **Shortcuts:** keep the within-centre metric and `group_prior` (HECKTOR centre alone:
  0.84 AUROC).

**Comparisons:** step 1 alone, step 2 alone, step 1 then step 2, and step 2 with and
without segmentation. These separate the effect of the medical domain from the effect of
supervision.

## 3D context: neighbouring slices as input channels

Input for a slice at z: a stack of slices at z-s, z, z+s (k = 3), or k = 5.

- **Gap s:** the crops are resampled to 1 mm, so for thick-slice MR (LLD-MMRI, some BraTS
  sequences) adjacent 1 mm slices are interpolated copies of one native slice. Set s to at
  least the native slice thickness (e.g. 3-5 mm, or per case from the original spacing).
- **k = 3, RGB slots (option 1):** the pretrained RGB patch embedding applies to the
  neighbours from step 0. That starting point is the frozen `dinov2_z3` baseline (testable
  in nnfoundation-bench first).
- **k channels, centre-slice init (option 2):** widen the patch embedding to k channels,
  give the centre channel the pretrained weights (summed over RGB) and the others zero.
  Step 0 is the plain 2D model, and training adds the neighbours. This is the safer start
  if the frozen `dinov2_z3` test is worse than single slices.
- **Train the patch embedding:** ExPLoRA's LoRA covers only Q and V inside the blocks, and
  the patch embedding is the only layer that sees the channels separately. Unfreeze it
  (about 0.6M parameters for ViT-L / 14 at k = 3), or put LoRA on it as AnyMC3D does.
- **Augmentations (easy to miss):** DINOv2's colour jitter (hue, saturation), random
  grayscale and solarisation treat channels as colours. On a z-stack they scramble the
  z information, and grayscale averages it away. Replace them with intensity
  augmentations applied identically to all channels: brightness, contrast, gamma, CT
  window jitter. Spatial augmentations (crops, flips, scale) already apply to all
  channels together; take local crops from the same slab.
- **Evaluation:** the probe uses the adapted encoder with the same k and s.
- **If slabs are not enough:**
  - 3D adapters between blocks (zero-initialised 3D conv or attention across neighbouring
    slices' tokens; MA-SAM / SAM-Med3D family). True 3D context at every depth with the
    2D pretraining kept.
  - A tubelet patch embedding (k x 14 x 14, ViViT-style, centre-slice init), which cuts
    the token count by k.

## Order of experiments

1. In nnfoundation-bench: the frozen `dinov2_z3` baseline (option 1 at step 0) and light
   per-task fine-tuning (attention head, per-task LoRA), which give the in-task
   references.
2. New repo: ExPLoRA on single slices, leave one dataset out; frozen probes in
   nnfoundation-bench.
3. Same with k = 3 / 5 slabs (option 2 init, patch embedding trained, augmentations
   adapted).
4. Step 2 (multi-task classification + segmentation) on top of the best step-1 adapter.
5. 3D adapters if slabs plateau.

## Open questions

- Native slice thickness per dataset (sets s).
- One adapter for CT + MR + PET, or one per modality. DINOv3's features degrade on PET.
- 1 channel vs RGB for the single-slice case.
- Which DINOv2 (with or without registers; ViT-L vs ViT-B to compare with Curia at equal
  size).
