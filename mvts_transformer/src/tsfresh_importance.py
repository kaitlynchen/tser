"""
Feature-importance analysis for the tsfresh+HGB baseline (see tsfresh_baseline.py), to understand
*which* engineered features the winning model actually relies on -- so we can reason about whether
LADAA / per-timestep MLP have the inductive bias to learn the same thing from raw timesteps, or
whether we should add an explicit regularizer/feature instead.

Requires tsfresh_baseline.py to have been run first for the given dataset (caches raw, unscaled
fit/val/test feature matrices + selected model config to ./tsfresh_cache/<DATASET>.pkl).

HistGradientBoostingRegressor has no native feature_importances_, so this uses permutation importance
(sklearn.inspection.permutation_importance) on the held-out val split, scored by RMSE increase.
Reports: (1) top individual tsfresh features, (2) importance aggregated by channel (dim_X), (3)
importance aggregated by feature family (the tsfresh computation, e.g. "mean", "fft_coefficient").

Usage: python tsfresh_importance.py <DATASET> [--top_n 25]
"""
import argparse
import pickle
import re
import warnings
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

CACHE_DIR = "./tsfresh_cache"

# Classification of tsfresh feature "families" (the token after the first "__" in a feature name)
# by whether they can be expressed as a weighted average of a per-timestep function of (x_t, t) alone
# -- i.e. representable by a patch=1, no-cross-timestep-mixing architecture (per-timestep MLP +
# position-aware weighted pooling, as used by local_cnn/conv_type=per_timestep in this project) --
# vs. families that require JOINT access to two (or more) *different* raw timesteps simultaneously
# (differences, lagged products, run-length/entropy/sequential measures), which structurally need
# cross-timestep mixing (e.g. LADAA's attention, or a fixed feature bank like --input_feature_bank).
# "two_pass" = separable in spirit but needs a global statistic (mean/std/extrema) computed first and
# then re-applied per-timestep -- not expressible in one pooling pass, but trivially fixable (e.g. via
# a normalization/LayerNorm-like pre-step) rather than needing genuine cross-timestep attention.
SEPARABLE_FAMILIES = {
    "mean", "median", "standard_deviation", "variance", "skewness", "kurtosis",
    "minimum", "maximum", "sum_values", "abs_energy", "quantile", "root_mean_square",
    "fft_coefficient", "fft_aggregated", "linear_trend", "linear_trend_timewise",
    "agg_linear_trend", "energy_ratio_by_chunks", "spkt_welch_density",
    "binned_entropy", "benford_correlation", "kurtosis", "skewness",
    "variance_larger_than_standard_deviation", "sum_of_reoccurring_values",
    "sum_of_reoccurring_data_points", "percentage_of_reoccurring_values_to_all_values",
    "percentage_of_reoccurring_datapoints_to_all_datapoints", "ratio_value_number_to_time_series_length",
}
TWO_PASS_FAMILIES = {
    "ratio_beyond_r_sigma", "large_standard_deviation", "symmetry_looking",
    "has_duplicate_max", "has_duplicate_min", "has_duplicate",
    "count_above", "count_below", "count_above_mean", "count_below_mean",
    "value_count", "range_count", "index_mass_quantile", "abs_energy",
    "first_location_of_maximum", "first_location_of_minimum",
    "last_location_of_maximum", "last_location_of_minimum",
}
JOINT_FAMILIES = {
    "mean_abs_change", "mean_change", "mean_second_derivative_central",
    "absolute_sum_of_changes", "autocorrelation", "partial_autocorrelation",
    "agg_autocorrelation", "c3", "cid_ce", "longest_strike_above_mean",
    "longest_strike_below_mean", "number_crossing_m", "number_peaks",
    "number_cwt_peaks", "ar_coefficient", "friedrich_coefficients",
    "max_langevin_fixed_point", "sample_entropy", "approximate_entropy",
    "cwt_coefficients", "time_reversal_asymmetry_statistic",
    "lempel_ziv_complexity", "permutation_entropy", "augmented_dickey_fuller",
    "change_quantiles", "fourier_entropy", "matrix_profile",
    "mean_n_absolute_max",
}


def classify_family(family):
    if family in JOINT_FAMILIES:
        return "joint"
    if family in TWO_PASS_FAMILIES:
        return "two_pass"
    if family in SEPARABLE_FAMILIES:
        return "separable"
    return "unclassified"


def parse_feature_name(name):
    """tsfresh names look like 'dim_3__fft_coefficient__attr_"abs"__coeff_1' or 'dim_0__mean'."""
    parts = name.split("__")
    channel = parts[0]  # e.g. "dim_3"
    family = parts[1] if len(parts) > 1 else "unknown"  # e.g. "fft_coefficient", "mean"
    return channel, family


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--top_n", type=int, default=25)
    parser.add_argument("--n_repeats", type=int, default=20)
    args = parser.parse_args()

    with open(f"{CACHE_DIR}/{args.dataset}.pkl", "rb") as f:
        cache = pickle.load(f)

    feature_names = cache["feature_names"]
    fit_X, val_X = cache["fit_X"], cache["val_X"]
    fit_y, val_y = cache["fit_y"], cache["val_y"]
    best_kind, best_params = cache["best_kind"], cache["best_params"]
    print(f"[{args.dataset}] selected model: {best_kind} {best_params}")

    scaler = StandardScaler().fit(fit_X)
    fit_Xs, val_Xs = scaler.transform(fit_X), scaler.transform(val_X)

    if best_kind == "ridge":
        model = Ridge(alpha=best_params["alpha"])
    else:
        model = HistGradientBoostingRegressor(
            max_depth=best_params["max_depth"], max_iter=best_params["max_iter"], random_state=0
        )
    model.fit(fit_Xs, fit_y)

    print(f"[{args.dataset}] running permutation importance on val split "
          f"(n={len(val_y)}, {fit_Xs.shape[1]} features, {args.n_repeats} repeats)...")
    result = permutation_importance(
        model, val_Xs, val_y, scoring="neg_root_mean_squared_error",
        n_repeats=args.n_repeats, random_state=0, n_jobs=-1,
    )
    importances = result.importances_mean  # RMSE *increase* when shuffled (higher = more important)

    order = np.argsort(importances)[::-1]

    print(f"\n[{args.dataset}] top {args.top_n} individual features (RMSE increase when permuted):")
    for i in order[:args.top_n]:
        print(f"  {importances[i]:+.4f}  {feature_names[i]}")

    # Aggregate by channel
    channel_importance = defaultdict(float)
    family_importance = defaultdict(float)
    for i, name in enumerate(feature_names):
        channel, family = parse_feature_name(name)
        channel_importance[channel] += max(importances[i], 0.0)
        family_importance[family] += max(importances[i], 0.0)

    print(f"\n[{args.dataset}] importance summed by channel (top 15):")
    for ch, imp in sorted(channel_importance.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {imp:+.4f}  {ch}")

    print(f"\n[{args.dataset}] importance summed by feature family (top 15):")
    for fam, imp in sorted(family_importance.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {imp:+.4f}  {fam}  [{classify_family(fam)}]")

    # Joint vs. separable vs. two_pass vs. unclassified mass (total permutation importance, clipped
    # at 0, so this is a share-of-signal breakdown, not a share of feature count).
    class_importance = defaultdict(float)
    class_unclassified_families = set()
    for name, imp in zip(feature_names, importances):
        _, family = parse_feature_name(name)
        cls = classify_family(family)
        class_importance[cls] += max(imp, 0.0)
        if cls == "unclassified":
            class_unclassified_families.add(family)
    total = sum(class_importance.values()) + 1e-12
    print(f"\n[{args.dataset}] importance mass by representability class:")
    for cls in ["separable", "two_pass", "joint", "unclassified"]:
        imp = class_importance.get(cls, 0.0)
        print(f"  {cls:12s}  {imp:8.4f}  ({100*imp/total:5.1f}% of total positive importance)")
    if class_unclassified_families:
        print(f"  (unclassified families seen: {sorted(class_unclassified_families)})")

    # Top joint-family features specifically, since these are the ones per-timestep MLP cannot
    # represent even in principle (no cross-timestep mixing before pooling).
    joint_idx = [i for i, n in enumerate(feature_names) if classify_family(parse_feature_name(n)[1]) == "joint"]
    if joint_idx:
        joint_order = sorted(joint_idx, key=lambda i: -importances[i])
        print(f"\n[{args.dataset}] top 'joint' (cross-timestep-required) features (any with "
              f"positive importance matter for this question):")
        for i in joint_order[:10]:
            if importances[i] > 0:
                print(f"  {importances[i]:+.4f}  {feature_names[i]}")
    else:
        print(f"\n[{args.dataset}] no 'joint' family features survived constant-column filtering.")


if __name__ == "__main__":
    main()
