# Navapur Food Delivery Time - AI Confluence 2026 (IIT Guwahati)

> **Note:** `submission.csv` in this repository is the final submission (identical to the notebook's `submission_v6.csv` output of section 9). The competition data files (`train.csv`, `test.csv`) must be downloaded from the portal and placed next to the notebook.

Predict `delivery_minutes` for 33,061 test orders. Metric: RMSE (lower is better).

**Result:** public leaderboard RMSE 6.18 for the final model (mean-prediction baseline 18.5, starter notebook ~17.9). The first LightGBM version had 5-fold CV RMSE ~7.13; later versions improved it step by step (see Method).

## Reproduce
1. Download `train.csv` and `test.csv` from the competition portal into this folder.
2. Open `navapur_delivery_time.ipynb` (Google Colab or Jupyter) and Run all.
3. Section 4 writes `submission.csv` (LightGBM only, public RMSE 6.9); section 5 writes `submission_v2.csv` (LightGBM + CatBoost blend); section 6 writes `submission_v3.csv` (adds rider-identity and demand-load features); section 7 writes `submission_v4.csv` (average of CatBoost models on two feature sets, 1500 iterations); section 9 writes `submission_v6.csv` (final: mean of 4 CatBoost models, 2 seeds x 2 feature sets; total notebook runtime 20+ min on CPU); section 8 writes `submission_v5.csv` ( same two feature sets, CatBoost trained to convergence, 4500 iterations). Section 8 takes 10+ minutes on CPU. Columns are `id,delivery_minutes`. Runtime is several minutes; seeds are fixed.

## Method
- Data comes from 3 delivery partners with different formats; identified by timestamp format and value precision.
- UTC (`Z`) timestamps converted to IST; mixed date formats unified.
- Payment method (11 spellings) and vehicle (12 spellings) normalised.
- Features: haversine/Manhattan distance, hour, weekday, meal-peak interaction, partner flags, rider-age-missing flag, restaurant (recovered from coordinates) and drop-zone counts plus out-of-fold smoothed target encodings.
- Model v1: LightGBM, averaged over 5 seeds.
- Model v2: 0.7 x CatBoost (3 seeds) + 0.3 x LightGBM (3 seeds); validation-fold RMSE 6.87 vs 7.05 for LightGBM alone. No external data, no manual labels.
- Model v3: adds rider identity (age+rating+vehicle gives ~290 riders; out-of-fold smoothed target encoding) and demand-load counts (orders sharing rider / date / date-hour / 3h block / restaurant-hour, from features only). Blend 0.8 CatBoost + 0.2 LightGBM. Fold-0 validation RMSE ~6.61 (v2 6.87). Date-level target encodings and sliding-window counts were tried and rejected.
- Model v4: mean of 4 CatBoost models (2 seeds x 2 feature sets); feature set B adds encodings of the 47 true riders (age+vehicle), exact customer location and restaurant rating x partner. Validation RMSE 6.52 (fold 0) and 6.48 (fold 1), vs ~6.58/6.54 for v3. Residual split-half analysis suggests a noise floor around 6.3-6.5.
- Model v5 (final): learning-curve analysis showed v4's CatBoost was under-trained (fold 1 validation RMSE 6.52 at 1500 iterations vs ~6.32 at 4500 with lr 0.08, flat afterwards; depth 6 much worse than 8). Final = mean of 2 CatBoost models (one per feature set), 4500 iterations each.
- Model v6 (final): average of four CatBoost models (4500 iterations, lr 0.08, depth 8; seeds 0-3; two per feature set) to reduce seed variance.