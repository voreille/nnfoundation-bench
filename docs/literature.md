# Related work: adapting 2D foundation models to 3D medical classification

Literature notes for the 2D slice-wise baselines (D38-D42) and the planned fine-tuning and
adaptation work. Last updated 2026-11-26, from a short search and not a systematic review.
Facts marked *(summary)* come from tool summaries of paper appendices and should be
checked against the papers before we rely on them.

## Where we stand

- Frozen 2D encoders run slice by slice, with ROI-mean patch tokens and a linear probe
  (rows B1-B9, C1-C18). On LLD-MMRI, DINOv2 ViT-L is at or above the nnFoundation ViT, and
  above Curia / Curia-2 (ViT-B) on 5 of 7 phases.
- Question: how to adapt the encoders. For the 3D models, the authors' recipe (glovita,
  T1). For DINOv2, LoRA, possibly a single adapter shared across all our tasks.

## 1. Slice-wise 2D foundation models for 3D volumes

### AnyMC3D (Liu et al., Siemens Healthineers, CVPR 2026, arXiv 2512.12887)

Closest to our setup.

- **Method:** each slice goes through a frozen 2D model. LoRA (rank 8, alpha 16) sits
  on the patch embedding and every self-attention projection. The CLS token of each slice
  is pooled over slices by attention against a learned task query, then a linear head.
  About 1.2M trainable parameters per task (DINOv3 ViT-L).
- **Training:** supervised, one task at a time; each task has its own LoRA, query and
  head on the shared frozen backbone. No shared adapter, no multi-task training, no test
  on unseen tasks. *(summary)* Focal loss; LR 1e-4 for LoRA and 1e-3 for the head and
  query; up to 100 epochs; best checkpoint on val AUC; crops around the organ from
  TotalSegmentator.
- **Results** (mean AUC over 10 tasks):
  - Adapted DINOv3: 0.894, equal to adapted Med-ImageInsight (0.894) and above
    MedGemma (0.866).
  - Frozen backbones with the same slice fusion: Med-ImageInsight 0.785, MedGemma 0.690.
  - Replacing average pooling by their fusion on DINOv3: +0.11 AUC.
  - DINOv3 does not beat DINOv2.
  - Attention pooling beats an LSTM or a Transformer over slices.
  - Above 3D CNNs, MST, M3T and the fully fine-tuned 3D foundation models MedicalNet and
    VoCo.
- **Tasks:** 12 CT and MR tasks: RSNA abdominal trauma (4 organs), PANORAMA, CT-RATE, and
  private chest, shoulder and head sets. None overlaps ours. The authors list PET as an
  open question.
- **Code:** no release found.
- **For us:**
  - The general-purpose model reaches the medical models once adapted, which matches
    B2 >= C2 on LLD-MMRI.
  - Their frozen baselines pool CLS tokens without an ROI, and our ROI-mean patch tokens
    are a different and probably stronger frozen baseline. Their "frozen vs adapted" gap
    is an upper bound on what we can expect.
  - Per-task LoRA is the in-task reference that any shared adapter has to beat.

### Medical Slice Transformer, MST (Müller-Franzes et al., Sci. Rep. 2025, arXiv 2411.15802)

- **Method:** DINOv2 on every slice, **fully fine-tuned**, plus a Transformer over the
  slice embeddings; the attention gives saliency maps.
- **Data:** breast MR (651 patients), chest CT (722), knee MR (1,199).
- **Results:** above a 3D ResNet on all three, most on knee MR (AUC 0.85 vs 0.69); not
  significant on chest CT.

### Raptor (arXiv 2507.08254)

Training-free volume embeddings from frozen 2D models. Same family as our B and C rows;
not read in detail.

### TomoGraphView (arXiv 2511.09605)

Slices along several directions, fused by a graph neural network. Not read in detail.

## 2. One shared encoder across datasets, task-specific heads

### Foundation Ark / Ark+ (Ma, Liang et al., ASU and Mayo Clinic; arXiv 2310.09507, PMC11095392)

- **Method:** supervised training of one encoder on many public chest X-ray datasets with
  different label sets. Each dataset has its own pluggable head, and training cycles over
  the datasets with a teacher-student (EMA) model to avoid forgetting.
- **Results:** above ImageNet-pretrained models and a self-supervised domain-adapted model
  on classification and segmentation. Ark+ extends it (also to fundus images).
- **Code:** github.com/jlianglab/ark.
- **For us:** this is our "pool all tasks, one encoder, one head per task" idea, but in
  2D, single modality (chest X-ray), with full fine-tuning rather than LoRA, and evaluated
  mostly in-domain.

### UMedPT (arXiv 2311.09847)

- **Method:** 17 tasks from 15 biomedical datasets (classification, segmentation,
  detection); shared blocks, task-specific heads and losses.
- **Results:** largest gains when the target data is scarce. 2D.

### Not found

A shared LoRA adapter for a 2D model trained across many **3D** CT / MR / PET tasks and
evaluated on **held-out** tasks. As far as this search goes, that experiment is open.

## 3. Self-supervised adaptation (continued pre-training)

### ExPLoRA (Khanna et al., ICML 2025, arXiv 2406.10973)

- **Method:** continue the DINOv2 (or MAE) self-supervised objective on the target
  domain, from the natural-image weights. Only 1-2 transformer blocks and the norms are
  unfrozen; every other layer gets LoRA.
- **Results:** state of the art on satellite imagery, sometimes above full domain
  pre-training. Up to +8% linear-probe accuracy with under 10% of the parameters of fully
  tuned approaches, and about 10x less compute than training from scratch. Also evaluated
  on WILDS (wildlife, medical, agriculture).
- **Teacher:** the standard DINOv2 self-distillation. The teacher is an EMA of the student
  ("θ′ is updated using an exponential-moving average of the student's parameters θ"),
  and both start from the pretrained DINOv2 weights (ViT-L without registers). Since
  LoRA's B starts at zero, student = teacher = DINOv2 at step 0. The paper does not say
  where the EMA applies. Only the trainable parts differ (the last block fully unfrozen,
  LoRA rank 64 on Q and V of the other blocks, every norm), so an EMA over them equals an
  EMA of the merged weights. The DINO / iBOT heads are not in the public checkpoints:
  they are initialised from scratch, trained, then discarded. Only the unfrozen block,
  LoRA and norms are kept (~6% of the encoder). *(summary)* EMA momentum 0.994 to 1.0
  (cosine); effective batch 1024 (32 x 32 accumulation); up to 200k iterations; 224 px
  global and 98 px local crops.
- **Cost:** ~100 GPU hours on fMoW vs 960+ for full pre-training; 90 on Camelyon17.
- **Linear-probe results:**
  - fMoW: 76.9-77.5 vs DINOv2 67.6-69.0; DINOv2 pre-trained from scratch on fMoW: 54.3.
  - Camelyon17 (histology): 94.4 vs 93.3.
  - iWildCam: worse than DINOv2 (63.0 vs 66.0); the authors attribute this to a small
    domain gap.
- **Code:** project page samar-khanna.github.io/ExPLoRA; a code release is not confirmed.
- **For us:** the parameter-efficient, label-free way to adapt DINOv2 to our slices.
  The pieces we would add on top of the DINOv2 training code: a slice loader with a
  foreground filter (Curia-2 collapsed without one), the 1-channel vs RGB choice, and
  intensity windows per modality.

### RAD-DINO (Microsoft, arXiv 2401.10815; scaling study arXiv 2509.12818)

- **Method:** DINOv2 pre-training continued on chest X-rays. Starting from DINOv2 weights
  helps, and the gains grow with data quantity and diversity.
- **Scaling study:** as few as 30k images of continued pre-training beat open-weight
  baselines. Image-only DINO training does better on lines and tubes, CLIP-style training
  on findings.

### MedDINOv3 (Li et al., arXiv 2509.02379)

- **Method:** DINOv3 adapted on CT-3M, 3.87M axial CT slices from 16 datasets, in three
  stages (self-distillation, Gram anchoring, a high-resolution stage). Evaluated on
  segmentation: AMOS22, BTCV, KiTS23, LiTS.
- **For us:** the KiTS23 images are in its pre-training pool (our `kits_*` tasks).

### Curia / Curia-2 (Raidium; arXiv 2509.06830, 2604.01987)

- **Method:** the DINOv2 recipe at hospital scale: 228M CT and MR images from one private
  hospital, no public data reported. Curia-2 adds content-aware cropping,
  anatomy-guided masking and SigReg in place of KoLeo, and trains at 256 px then 512 px.
- **Pitfall:** Curia-2's plain ViT-B run collapsed (46.9 average) until crops had to
  contain at least 30% foreground.
- **Evaluation:** frozen encoder with a small head; their trainer fits an
  attention-pooling head, not the backbone.

### "Does DINOv3 set a new medical vision standard?" (arXiv 2509.06467)

DINOv3 is a strong baseline across 2D and 3D medical classification and segmentation, but
its features degrade on PET, whole-slide images and electron microscopy.

### Why nnFoundation is an MAE and not a DINOv2 (arXiv 2609.26924; SSL3D challenge)

Checked 2026-11-26 in the paper (arXiv HTML; Sec. 7-10 and the supplement not read) and
in the code.

- **Method selection (Sec. 4.2, Fig. 6):** independent teams optimised MAE, DINOv2 and
  contrastive learning on the same ~630k public volumes, 400 A100 GPU hours of pretraining
  per method. "MAE pretraining outperforms DINO and CLR on a development benchmark (five
  segmentation, two classification, two detection tasks)", so MAE was scaled up. The
  benchmark is most likely fine-tuned (downstream runs fit "a single A100 40GB GPU with
  batch size two"), not frozen probes. Scores only in Fig. 6 (not read).
- **Their DINOv2 (Sec. 5.3):** "modified DINOv2", Primus-M-style (24 blocks, 16 heads,
  width 864, patch 8), global / local crops 96³ / 48³, nnU-Net augmentations, 400
  epochs. The paper does not say what "modified" means: no CLS, registers or loss terms
  are named. Its code is not in the public `MIC-DKFZ/nnssl` (`nnFoundation` branch,
  bd81012): MAE, SimMIM, contrastive and other trainers only.
- **SSL3D challenge entry "gamma" (MICCAI 2025, "DINOv2 Self-Distillation", Primus-M):**
  code `xdoni4/ct-dino` (55fef92) on a 3D fork of Meta's dinov2 (`xdoni4/dinov2@b80d4d6`).
  Config `vitm16_3d_openneuro.yaml`: `use_cls: False`, `num_register_tokens: 0`, DINO +
  iBOT heads (separate), KoLeo 0.1 (default), 2 global 128³ + 4 local 64³ crops, 500
  epochs. **Without a CLS token the image token is the mean of the patch tokens**
  (`x_norm[:, 0] if self.use_cls else x_norm.mean(dim=1)`), and the DINO loss and KoLeo
  apply to it. So the image-level objective is kept, on a mean-pooled token. Primus has no
  CLS slot: the converter to Primus-M drops the CLS position embedding, which is likely
  why (our reading, not stated). Possibly related to the paper's Sec. 5.3 model (same
  Primus-M, patch 8, width 864) but with different crops; not confirmed to be the same
  code.
- **For this repo:** a mean-pooled DINO loss trains the average of the patch tokens to be
  semantic, which is close to our ROI-mean probe. The comparison that decided nnFoundation
  (fine-tuned, mostly dense tasks, a small DINOv2) says nothing about frozen 3D
  embeddings. The gamma checkpoint is public (`MIC-DKFZ/SSL3D-checkpoints`,
  `Primus-M/gamma/gamma_PrimusM.pth`, CC BY 4.0): the only 3D DINO-style model we could
  probe frozen next to F2 and B2 (backlog).
- **Compute (paper):** final ViT ~12,500 A100 GPU hours ("130 hours on 96 GPUs"), CNN
  ~500; ~25,000 A100 GPU hours per team for method development; the whole evaluation
  suite "more than 50,000 A100 GPU-hours". No time per fine-tuning run is given. Ours (T1,
  ViT, 100 x 50 x 32 schedule): ~30 min per epoch on one H100, so ~50 GPU hours per fold.

## 4. LoRA vs full fine-tuning of DINOv2 on medical images

- **DINOv2 on radiology benchmarks** (Baharoon et al., arXiv 2312.02366):
  - X-ray, CT and MR; classification and segmentation; 2D and 3D.
  - LoRA results only on chest X-ray: ViT-g LoRA 0.767 / 0.823 vs full fine-tuning
    0.769 / 0.848 (NIH / CheXpert), with under 1% of the parameters.
- **"Less Could Be Better"** (Lian et al., arXiv 2401.12215):
  - On chest X-rays, LoRA beats full fine-tuning for natural-image DINOv2 (ViT-L 72.5
    vs 70.9; ViT-B 70.3 vs 66.6).
  - Fully fine-tuned DINOv2 is well below the medical baseline.

## 5. Why AnyMC3D adapts with labels, and not with a self-supervised objective

AnyMC3D adapts each task with supervision, and the paper does not test self-supervised
adaptation. Plausible reasons (ours, not theirs):

- **Cost:** a supervised per-task LoRA takes hours on one GPU. Continued DINO
  pre-training needs a teacher-student pair, multi-crop views, many iterations and a
  large image pool: RAD-DINO used about 800k X-rays, MedDINOv3 3.87M slices, Curia 228M.
- **Fragility:** DINO-style training can collapse. Curia-2's ViT-B did until the
  foreground rule. Large batches and hyperparameter tuning are needed. A per-task
  supervised loss has no such failure mode.
- **Their claim is about adaptation, not domain:** supervised adaptation is what closes the
  gap between general and medical models. A medical model is itself a
  self-supervised-adapted model, so their MII and MedGemma rows already stand in for
  "SSL on medical images" to some extent.
- **Supervised adaptation fits the target directly:** for one task with labels, it
  optimises the metric being evaluated. Self-supervised adaptation pays off when the
  adapted encoder is reused frozen across many tasks, including unlabelled ones, which is
  our goal rather than theirs.

**For us,** a self-supervised adapter is attractive:
- It uses no labels, so no label leakage across tasks.
- It gives one adapter for every task, ExPLoRA style.
- The frozen-probe protocol applies unchanged.

It still sees the images of every task, so its evaluation also needs held-out datasets
(leave one dataset out) or a global per-dataset split.

## 6. Experiment ladder this suggests (proposal; becomes a Dn once decided)

All rows use the same crops, splits and probes. DINOv2 ViT-L first.

| Step | Adaptation | Labels | What it tells |
|---|---|---|---|
| a | none: frozen ROI-mean probe (B2) | no | current baseline |
| b | frozen + attention-pooling head over ROI tokens (as Curia's trainer, AnyMC3D frozen) | per task | gain from a learned pooling alone |
| c | per-task LoRA + attention head (AnyMC3D recipe) | per task | in-task upper bound |
| d | one LoRA shared across tasks, task heads (Ark / UMedPT style), leave one dataset out | other datasets | does supervised multi-task adaptation transfer to unseen medical tasks? |
| e | ExPLoRA-style self-supervised LoRA on our slices (DINOv2 objective), leave one dataset out | none | label-free domain adaptation; compare with d, and d after e |

Open points before d and e:
- **Shared patients:** a patient-level split must be shared by all tasks of one dataset.
  LLD-MMRI phases, STOIC, HECKTOR CT / PET, KiTS, BraTS and UPENN sequences share
  patients, and our splits are drawn per task.
- **Shortcuts:** centre / scanner cues (HECKTOR centre alone: 0.84 AUROC). Keep the
  within-centre metric and the `group_prior` reference.
- **Mixed modalities:** CT, MR and PET together, or one adapter per modality.

Design notes for a separate adapter repo (ExPLoRA, multi-task, segmentation, slabs as
channels): `docs/adapter_repo_notes.md`.

## Sources

- AnyMC3D: https://arxiv.org/abs/2512.12887 ;
  https://openaccess.thecvf.com/content/CVPR2026/html/Liu_Revisiting_2D_Foundation_Models_for_Scalable_3D_Medical_Image_Classification_CVPR_2026_paper.html
- Medical Slice Transformer: https://arxiv.org/abs/2411.15802 ;
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12227771/
- Raptor: https://arxiv.org/abs/2507.08254
- TomoGraphView: https://arxiv.org/abs/2511.09605
- 3DINO (3D DINOv2): https://arxiv.org/abs/2501.11755
- Foundation Ark: https://arxiv.org/abs/2310.09507 ;
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11095392 ; https://github.com/jlianglab/ark
- UMedPT: https://arxiv.org/abs/2311.09847
- ExPLoRA: https://arxiv.org/abs/2406.10973
- RAD-DINO: https://arxiv.org/abs/2401.10815 ; scaling study:
  https://arxiv.org/abs/2509.12818
- MedDINOv3: https://arxiv.org/abs/2509.02379
- DINOv3 medical benchmark: https://arxiv.org/abs/2509.06467
- nnFoundation: https://arxiv.org/abs/2609.26924 ; code https://github.com/MIC-DKFZ/nnssl
- SSL3D checkpoints: https://huggingface.co/MIC-DKFZ/SSL3D-checkpoints ; gamma's 3D DINOv2:
  https://github.com/xdoni4/ct-dino , https://github.com/xdoni4/dinov2
- Curia: https://arxiv.org/abs/2509.06830 ; Curia-2: https://arxiv.org/abs/2604.01987
- DINOv2 on radiology benchmarks: https://arxiv.org/abs/2312.02366
- Less Could Be Better: https://arxiv.org/abs/2401.12215
