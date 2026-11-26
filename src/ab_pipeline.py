import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import (
    proportions_ztest,
    confint_proportions_2indep,
    proportion_effectsize,
)
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.multitest import multipletests


def load_and_clean_data(ab_path: str, countries_path: str) -> tuple[pd.DataFrame, dict]:
    """Audits telemetry mismatches, deduplicates users, and merges country data."""
    df_raw = pd.read_csv(ab_path)
    df_countries = pd.read_csv(countries_path)

    audit_log = {"raw_rows": len(df_raw)}

    # 1. Identify and remove group vs. landing_page mismatches
    valid_mask = (
        ((df_raw["group"] == "treatment") & (df_raw["landing_page"] == "new_page"))
        | ((df_raw["group"] == "control") & (df_raw["landing_page"] == "old_page"))
    )
    audit_log["mismatch_rows_removed"] = int((~valid_mask).sum())
    df_clean = df_raw[valid_mask].copy()

    # 2. Sort by timestamp and keep first exposure per user (Intent-to-Treat)
    df_clean["timestamp"] = pd.to_datetime(df_clean["timestamp"])
    df_clean = df_clean.sort_values("timestamp")
    audit_log["duplicate_users_removed"] = int(df_clean.duplicated(subset=["user_id"]).sum())
    df_clean = df_clean.drop_duplicates(subset=["user_id"], keep="first")

    # 3. Merge geographic dimension
    df_clean = df_clean.merge(df_countries, on="user_id", how="inner")
    audit_log["final_clean_users"] = len(df_clean)

    return df_clean, audit_log


def check_srm_and_power(df: pd.DataFrame, alpha: float = 0.05, power: float = 0.80) -> dict:
    """Checks Sample Ratio Mismatch (SRM) and computes achieved MDE."""
    counts = df["group"].value_counts()
    n_ctrl, n_trt = int(counts["control"]), int(counts["treatment"])
    total = n_ctrl + n_trt

    # Chi-Square SRM Test (50/50 expected split)
    chi2_stat, srm_p = stats.chisquare(f_obs=[n_ctrl, n_trt], f_exp=[total * 0.5, total * 0.5])

    # Post-hoc MDE calculation
    baseline_rate = df[df["group"] == "control"]["converted"].mean()
    power_analysis = NormalIndPower()
    min_cohen_h = power_analysis.solve_power(
        nobs1=min(n_ctrl, n_trt), alpha=alpha, power=power, ratio=1.0, alternative="two-sided"
    )
    # Approximate absolute MDE from Cohen's h
    mde_rate = np.sin(np.arcsin(np.sqrt(baseline_rate)) + min_cohen_h / 2) ** 2
    abs_mde = mde_rate - baseline_rate

    return {
        "n_control": n_ctrl,
        "n_treatment": n_trt,
        "treatment_share": round(n_trt / total, 5),
        "srm_p_value": round(float(srm_p), 6),
        "srm_passed": bool(srm_p >= 0.001),
        "baseline_conversion": round(float(baseline_rate), 4),
        "detectable_abs_mde_pct": round(float(abs_mde * 100), 3),
    }


def run_frequentist_and_bayesian(df: pd.DataFrame, n_sim: int = 100_000, seed: int = 42) -> dict:
    """Evaluates primary conversion lift using Z-Test and Beta-Binomial Bayesian posterior."""
    ctrl = df[df["group"] == "control"]["converted"]
    trt = df[df["group"] == "treatment"]["converted"]

    c_conv, c_n = int(ctrl.sum()), len(ctrl)
    t_conv, t_n = int(trt.sum()), len(trt)

    # Frequentist Z-Test
    z_stat, p_val = proportions_ztest([t_conv, c_conv], [t_n, c_n], alternative="two-sided")
    ci_low, ci_high = confint_proportions_2indep(t_conv, t_n, c_conv, c_n, method="wald")

    p_ctrl, p_trt = c_conv / c_n, t_conv / t_n
    abs_lift = p_trt - p_ctrl

    # Bayesian Beta(1, 1) uniform prior -> Beta(1 + conv, 1 + non_conv)
    rng = np.random.default_rng(seed)
    ctrl_samples = rng.beta(1 + c_conv, 1 + (c_n - c_conv), size=n_sim)
    trt_samples = rng.beta(1 + t_conv, 1 + (t_n - t_conv), size=n_sim)

    prob_trt_better = float(np.mean(trt_samples > ctrl_samples))
    # Expected loss of choosing treatment when control is actually better
    expected_loss_trt = float(np.mean(np.maximum(ctrl_samples - trt_samples, 0)))

    return {
        "control_cr_pct": round(p_ctrl * 100, 3),
        "treatment_cr_pct": round(p_trt * 100, 3),
        "abs_lift_pct": round(abs_lift * 100, 3),
        "ci_95_abs_pct": (round(ci_low * 100, 3), round(ci_high * 100, 3)),
        "z_stat": round(float(z_stat), 4),
        "p_value": round(float(p_val), 4),
        "bayesian_prob_trt_wins": round(prob_trt_better, 4),
        "bayesian_expected_loss_pct": round(expected_loss_trt * 100, 4),
    }


def analyze_country_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Tests segment-level conversion lift with Benjamini-Hochberg FDR correction."""
    results = []
    for country, sub in df.groupby("country"):
        ctrl = sub[sub["group"] == "control"]["converted"]
        trt = sub[sub["group"] == "treatment"]["converted"]
        _, p_val = proportions_ztest([trt.sum(), ctrl.sum()], [len(trt), len(ctrl)])
        results.append({
            "country": country,
            "users": len(sub),
            "control_cr_pct": round(ctrl.mean() * 100, 3),
            "treatment_cr_pct": round(trt.mean() * 100, 3),
            "abs_lift_pct": round((trt.mean() - ctrl.mean()) * 100, 3),
            "raw_p_value": p_val,
        })

    seg_df = pd.DataFrame(results)
    _, seg_df["fdr_adj_p_value"], _, _ = multipletests(seg_df["raw_p_value"], method="fdr_bh")
    seg_df["raw_p_value"] = seg_df["raw_p_value"].round(4)
    seg_df["fdr_adj_p_value"] = seg_df["fdr_adj_p_value"].round(4)
    return seg_df


def fit_interaction_logit(df: pd.DataFrame):
    """Fits logistic regression testing treatment x country interaction effects."""
    df_model = df.copy()
    df_model["is_treatment"] = (df_model["group"] == "treatment").astype(int)
    model = smf.logit("converted ~ is_treatment * C(country, Treatment(reference='US'))", data=df_model).fit(disp=False)
    return model


if __name__ == "__main__":
    df_clean, audit = load_and_clean_data("data/raw/ab_data.csv", "data/raw/countries.csv")
    print("1. Telemetry Audit:", audit)
    print("2. SRM & Power:", check_srm_and_power(df_clean))
    print("3. Inference Results:", run_frequentist_and_bayesian(df_clean))
    print("\n4. Country Segmentation:\n", analyze_country_segments(df_clean))
    print("\n5. Logistic Interaction Summary:\n", fit_interaction_logit(df_clean).summary())