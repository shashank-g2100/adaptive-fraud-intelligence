from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


def generate_temporal_contextual_features(
    df: pd.DataFrame,
    window_sizes: List[int] = [10, 50, 200],
    time_windows_seconds: List[int] = [300, 3600],
    include_time_features: bool = True,
    include_amount_features: bool = True,
    include_activity_features: bool = True,
    include_temporal_behaviour: bool = True,
    include_contextual_deviations: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Causal temporal-contextual feature engineering engine.
    All rolling and expanding calculations use shifted historical windows (.shift(1))
    so no future observation or current target ever leaks into historical baselines.
    """
    if "Time" not in df.columns or "Amount" not in df.columns:
        raise ValueError("DataFrame must include 'Time' and 'Amount' columns.")

    work = df.sort_values("Time", kind="mergesort").reset_index(drop=True).copy()
    engineered_cols: List[str] = []

    time_vals = work["Time"].astype(float)
    amount_vals = np.clip(work["Amount"].astype(float), 0.0, None)
    log_amount = np.log1p(amount_vals)

    # Identify optional entity column if available (never invented for anonymized PCA datasets)
    entity_col = next((c for c in work.columns if c.lower() in {"customer_id", "card_id", "account_id"}), None)

    def grouped_series(series: pd.Series):
        return series.groupby(work[entity_col], sort=False) if entity_col else series

    # Shifted historical amount series (strictly prior transactions)
    prev_amount = grouped_series(amount_vals).shift(1) if entity_col else amount_vals.shift(1)
    prev_time = grouped_series(time_vals).shift(1) if entity_col else time_vals.shift(1)

    # A. Time-Based Features
    if include_time_features:
        t_min = float(time_vals.min())
        t_span = max(1.0, float(time_vals.max() - t_min))
        work["tc_rel_time_norm"] = (time_vals - t_min) / t_span
        work["tc_time_diff_prev"] = (time_vals - prev_time).fillna(0.0).clip(lower=0.0)
        # 24-hour cyclic time features from Time (seconds)
        angle = 2.0 * np.pi * ((time_vals % 86400.0) / 86400.0)
        work["tc_hour_sin"] = np.sin(angle)
        work["tc_hour_cos"] = np.cos(angle)
        engineered_cols.extend(["tc_rel_time_norm", "tc_time_diff_prev", "tc_hour_sin", "tc_hour_cos"])

    # B. Amount-Based Contextual Features (causal shifted rolling statistics)
    if include_amount_features:
        work["tc_log_amount"] = log_amount
        engineered_cols.append("tc_log_amount")

        # Expanding historical mean & std (strictly prior)
        if entity_col:
            hist_mean = grouped_series(prev_amount).transform(lambda s: s.expanding(min_periods=1).mean())
            hist_std = grouped_series(prev_amount).transform(lambda s: s.expanding(min_periods=2).std()).fillna(1.0)
        else:
            hist_mean = prev_amount.expanding(min_periods=1).mean()
            hist_std = prev_amount.expanding(min_periods=2).std().fillna(1.0)

        hist_mean = hist_mean.fillna(amount_vals.iloc[0] if len(amount_vals) else 0.0)
        hist_std = hist_std.replace(0.0, 1.0).fillna(1.0)
        work["tc_amount_zscore_hist"] = ((amount_vals - hist_mean) / hist_std).clip(-10.0, 10.0)
        engineered_cols.append("tc_amount_zscore_hist")

        for w in sorted(set(window_sizes)):
            if entity_col:
                rm = grouped_series(prev_amount).transform(lambda s: s.rolling(w, min_periods=1).mean())
                rs = grouped_series(prev_amount).transform(lambda s: s.rolling(w, min_periods=2).std())
            else:
                rm = prev_amount.rolling(w, min_periods=1).mean()
                rs = prev_amount.rolling(w, min_periods=2).std()
            rm = rm.fillna(hist_mean)
            rs = rs.fillna(0.0)
            col_rm = f"tc_roll_amt_mean_{w}"
            col_rs = f"tc_roll_amt_std_{w}"
            work[col_rm] = rm
            work[col_rs] = rs
            engineered_cols.extend([col_rm, col_rs])

        base_w = sorted(set(window_sizes))[0]
        base_rm = work[f"tc_roll_amt_mean_{base_w}"]
        base_rs = work[f"tc_roll_amt_std_{base_w}"].replace(0.0, 1.0)
        work["tc_amount_anomaly_score"] = (np.abs(amount_vals - base_rm) / (base_rs + 1.0)).clip(0.0, 20.0)
        engineered_cols.append("tc_amount_anomaly_score")

    # C. Recent Transaction Activity (causal sliding time windows via searchsorted)
    if include_activity_features:
        t_np = time_vals.to_numpy(dtype=np.float64)
        amt_np = amount_vals.to_numpy(dtype=np.float64)
        prefix_amt = np.concatenate([[0.0], np.cumsum(amt_np)])
        prefix_amt_sq = np.concatenate([[0.0], np.cumsum(amt_np ** 2)])

        for tw in sorted(set(time_windows_seconds)):
            # Count and stats of transactions strictly in [t - tw, t) (index < i)
            left_idx = np.searchsorted(t_np, t_np - tw, side="left")
            idx_i = np.arange(len(t_np))
            counts = np.maximum(0, idx_i - left_idx)
            sum_amt = prefix_amt[idx_i] - prefix_amt[left_idx]
            sum_sq = prefix_amt_sq[idx_i] - prefix_amt_sq[left_idx]

            safe_c = np.maximum(counts, 1)
            mean_tw = sum_amt / safe_c
            var_tw = np.maximum(0.0, (sum_sq / safe_c) - (mean_tw ** 2))
            std_tw = np.sqrt(var_tw)

            c_name = f"tc_tx_count_{tw}s"
            f_name = f"tc_tx_freq_{tw}s"
            m_name = f"tc_avg_amt_{tw}s"
            v_name = f"tc_amt_var_{tw}s"

            work[c_name] = counts.astype(float)
            work[f_name] = counts.astype(float) / max(1.0, float(tw) / 60.0)  # tx per minute
            work[m_name] = np.where(counts > 0, mean_tw, 0.0)
            work[v_name] = np.where(counts > 1, std_tw, 0.0)
            engineered_cols.extend([c_name, f_name, m_name, v_name])

        if len(time_windows_seconds) >= 2:
            tw_s, tw_l = sorted(set(time_windows_seconds))[0], sorted(set(time_windows_seconds))[-1]
            work["tc_freq_change_ratio"] = (work[f"tc_tx_freq_{tw_s}s"] + 1e-4) / (work[f"tc_tx_freq_{tw_l}s"] + 1e-4)
            engineered_cols.append("tc_freq_change_ratio")

    # D. Temporal Behaviour (successive differences & short vs long activity)
    if include_temporal_behaviour:
        work["tc_delta_amt_prev"] = (amount_vals - prev_amount).fillna(0.0)
        prev_td = work["tc_time_diff_prev"].shift(1).fillna(1.0).replace(0.0, 1.0) if "tc_time_diff_prev" in work.columns else 1.0
        cur_td = work["tc_time_diff_prev"] if "tc_time_diff_prev" in work.columns else (time_vals - prev_time).fillna(0.0)
        work["tc_interarrival_ratio"] = (cur_td / prev_td).clip(0.0, 50.0)
        engineered_cols.extend(["tc_delta_amt_prev", "tc_interarrival_ratio"])

        if len(window_sizes) >= 2:
            w_s, w_l = sorted(set(window_sizes))[0], sorted(set(window_sizes))[-1]
            c_s = f"tc_roll_amt_mean_{w_s}"
            c_l = f"tc_roll_amt_mean_{w_l}"
            if c_s in work.columns and c_l in work.columns:
                work["tc_short_long_amt_ratio"] = ((work[c_s] + 1.0) / (work[c_l] + 1.0)).clip(0.0, 20.0)
                engineered_cols.append("tc_short_long_amt_ratio")

    # E. Contextual Deviations (PCA norm shift + historical amount ratio)
    if include_contextual_deviations:
        pca_cols = [c for c in work.columns if c.startswith("V") and c[1:].isdigit()]
        if pca_cols:
            pca_norm = np.sqrt((work[pca_cols].astype(float) ** 2).sum(axis=1))
            prev_norm = pca_norm.shift(1)
            norm_mean = prev_norm.expanding(min_periods=1).mean().fillna(pca_norm.iloc[0])
            norm_std = prev_norm.expanding(min_periods=2).std().replace(0.0, 1.0).fillna(1.0)
            work["tc_pca_l2_norm"] = pca_norm
            work["tc_pca_norm_deviation"] = ((pca_norm - norm_mean) / norm_std).clip(-10.0, 10.0)
            engineered_cols.extend(["tc_pca_l2_norm", "tc_pca_norm_deviation"])

        work["tc_amt_ratio_prev"] = ((amount_vals + 1.0) / (prev_amount.fillna(amount_vals) + 1.0)).clip(0.0, 50.0)
        engineered_cols.append("tc_amt_ratio_prev")

    work[engineered_cols] = work[engineered_cols].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return work, engineered_cols


def compute_feature_analytics(
    train_df: pd.DataFrame,
    engineered_cols: List[str],
) -> Dict[str, Any]:
    """
    Computes feature correlations and Random Forest feature importances
    strictly on the training partition to prevent target leakage.
    """
    from sklearn.ensemble import RandomForestClassifier

    base_cols = [c for c in train_df.columns if (c.startswith("V") and c[1:].isdigit()) or c in {"Time", "Amount"}]
    all_cols = base_cols + [c for c in engineered_cols if c in train_df.columns]
    if "Class" not in train_df.columns or len(train_df["Class"].unique()) < 2:
        return {"correlations": [], "importance": []}

    corr = train_df[all_cols].corrwith(train_df["Class"]).dropna()
    correlations = [
        {
            "feature": f,
            "correlation": round(float(v), 4),
            "is_engineered": f in engineered_cols,
        }
        for f, v in corr.reindex(corr.abs().sort_values(ascending=False).index).head(25).items()
    ]

    sample_df = train_df if len(train_df) <= 30000 else train_df.iloc[-30000:]
    rf = RandomForestClassifier(
        n_estimators=60,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(sample_df[all_cols].fillna(0.0), sample_df["Class"].astype(int))
    imp_pairs = sorted(zip(all_cols, rf.feature_importances_), key=lambda x: x[1], reverse=True)
    importance = [
        {
            "feature": f,
            "importance": round(float(val), 5),
            "is_engineered": f in engineered_cols,
        }
        for f, val in imp_pairs[:25]
    ]

    return {"correlations": correlations, "importance": importance}
