# Reproducing the BIOSIG 2026 paper

*What Does Supervised Adaptation Keep for Face PAD?* — Mudgalgundurao, Bours, Schuch, Ramachandra, Raja.

These are the original scripts behind the paper's numbers. Apart from the renames and the path change listed under "Changes for release", they are unchanged. For new models, use the `padprobe` package at the repository root, which generalises these scripts.

## Pipeline

```bash
# 1. Features (one cache per backbone; face crops with MTCNN, margin 0.2)
python extract_features.py --face-crop --backbone clip --clip-model ViT-L-14 \
    --clip-pretrained openai --output feats_all_v2_clip.npz \
    --genuine-physical <bona fide frames> ... \
    --attack oulu_print:physical:<dir> --attack oulu_replay:physical:<dir> ...
#   --backbone dinov2 --clip-model dinov2_vitl14   -> feats_v2_dino.npz
#   --backbone resnet                               -> feats_v2_resnet.npz
#   --backbone efficientnet                         -> feats_v2_efficientnet.npz
# Attack names must be the 14 raw labels of Table 1 (oulu_print, casia_screen, ...).

# FLIP features (run from inside the FLIP repository)
python extract_flip.py --cache feats_all_v2_clip.npz --ckpt <flip_mcl_OULU.pth> \
    --out feats_flip_mcl_oulu.npz
```

| Paper result | Script | Command |
|---|---|---|
| Table 2, Table 3 (asymmetry, PAD AUC) | `probing_paired.py` | `FEATS_DIR=<dir> bash run_dumps.sh` |
| Table 3 Top-8 PCs, Table 5, Fig. 1b | `spectral_analysis.py` | `python spectral_analysis.py --features <feats>.npz` |
| Table 4 Random-init row | `random_init_probe.py` | `python random_init_probe.py --features feats_all_v2_clip.npz --seeds 5` |
| Table 4 other rows | `supervision_ablation.py` | `python supervision_ablation.py --features feats_all_v2_clip.npz --seeds 5` |
| §5.2 bottleneck control | `bottleneck_sweep.py` | `python bottleneck_sweep.py --features feats_all_v2_clip.npz` |
| §5.2 leave-one-dataset-out | `probing_hardened.py` | `python probing_hardened.py --features <feats>.npz --seeds 3 --lodo-all` |
| §5.4 INLP nullspace | `corpus_ablation.py` | `python corpus_ablation.py feats_all_v2_clip.npz --json ablation_clip.json` |
| §5.4 unseen attack | `unseen_type_generalization.py` | `python unseen_type_generalization.py --features <feats>.npz --seeds 5` |
| Fig. 1a, Fig. 1b | `make_figures.py` + `parsed_data.py` | `python make_figures.py` |
| Fig. 1b (band version) | `fig1b_spectral_bands.py` | `python fig1b_spectral_bands.py --style bars` |

## Known differences between the paper text and these scripts

- **Table 2 brackets.** The caption says min–max, but `probing_paired.py` prints 2.5–97.5 percentiles. With 5 seeds, these are interpolated values, not the true min and max.
- **Seeds.** §4.1 states 5 seeds. `spectral_analysis.py` and `bottleneck_sweep.py` default to 3, and `corpus_ablation.py` also uses 3.
- **Heads.** `bottleneck_sweep.py` uses d→w→w→1. `corpus_ablation.py` uses d→256→256→1 trained with Adam for 30 epochs at batch 512, on standardised inputs. Neither is the MLP2 head of §4.1.
- **Corpus labels.** `random_init_probe.py` and `corpus_ablation.py` take the corpus from the group prefix. The other scripts match tokens in the file paths.
- **LODO metric.** `probing_hardened.py` uses a multi-class corpus probe, not the pairwise one.
- **FLIP.** FLIP is ViT-B/16 with 512-d features, so its last band in Table 5 is PC 385–512. The checkpoint was trained on CASIA, Replay-Attack and MSU.
- **Hand-entered numbers.** `PAIRED_PAIRWISE` in `parsed_data.py` was entered by hand. `parse_logs.py` and the experiment logs that generated the rest of the file are not included.

## Changes for release

- `suoervision_ablation.py` was renamed to `supervision_ablation.py`.
- `probing_paired_010826.py` was renamed to `probing_paired.py`. It replaces the older version, adding score dumps and a fixed significance star.
- `make_figs.py` was renamed to `make_figures.py`, and `fig2b_spectral.py` to `fig1b_spectral_bands.py`.
- `flip_preproc.py` was renamed to `extract_flip.py`.
- `run_dumps.sh` now reads the features folder from `$FEATS_DIR` instead of a hard-coded path.
