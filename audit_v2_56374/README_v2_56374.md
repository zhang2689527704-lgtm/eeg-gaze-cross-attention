# TemporalMaskedEEGNet — Versioned Artifact Manifest (`v2.0-56374`)

This release documents the exact code, configurations, seeds, and held-out prediction registries reproducing every table, figure, and statistical test in the revised IEEE Access manuscript **# Access-2026-56374**:

> *TemporalMaskedEEGNet: A temporally masked cross-attention framework for probing EEG–gaze temporal predictability*  
> Man Zhang, Ranqi Zhang, Yuping Qin (Senior Member, IEEE)

## Summary of Audited Protocol

- **Dataset**: BALLADEER ADHD Attention Robots task (`158` listed -> `126` complete -> `125` QC-passed -> `118` paired with `>= 30` held-out windows; `43,978` candidate windows -> `38,360` QC-passed windows after `250 uV` EEG PTP filtering).
- **Nested CV**: 5 outer participant folds (`seed=42`, 25 outer test / 100 outer train per fold); inner split (`seed=1000+fold`, 80 inner train / 20 inner validation per fold); normalization fit exclusively on inner-train participants.
- **Seeds**: `3` seeds (`42, 43, 44`) per fold for every neural model, modality variant, ablation, single-band model, capacity-matched `LTC_h64`, and permutation control; `1` deterministic fit per fold for statistical baselines.
- **Mask verification**: `max_attention_on_blocked = 0.0` and `mean_row_mass = 1.000000` verified in both `train()` and `eval()` modes for both `TempAlignEEGNet` and `TempStructNet`.
- **Causal preprocessing audit**: Strictly causal past-only control (`past_boundary_max_error = 0.0`, 35,321 eligible windows, 115 participants) yields `offline_full = 0.2353 [0.2085, 0.2632]` vs `past_only_full = 0.2330 [0.2051, 0.2608]` (`diff = +0.0023 [-0.0070, +0.0125]`).

## Item-to-Artifact Mapping

See `ARTIFACT_MANIFEST.json` in this directory and Table 10 of the revised manuscript for the complete mapping linking every table (`Tables 1–10`) and figure (`Figs. 1–13`) to its generating script, configuration, seed list, and saved held-out prediction files.
