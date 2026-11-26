from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep

from ab_pipeline import load_and_clean_data

# Resolve project root paths cleanly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Global styling for clean, portfolio-ready figures
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.sans-serif": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {"control": "#2b5c8f", "treatment": "#d95f02"}


def plot_cumulative_trends(df: pd.DataFrame) -> Path:
    """
    Chart 1: Daily Sample Ratio Balance & Cumulative Conversion Rate Trajectory.
    Checks for novelty effects, seasonality, and assignment drift over time.
    """
    df_ts = df.copy()
    df_ts["date"] = df_ts["timestamp"].dt.floor("D")

    daily = (
        df_ts.groupby(["date", "group"])
        .agg(users=("converted", "count"), conversions=("converted", "sum"))
        .unstack("group")
    )

    # Cumulative metrics
    cum_users_ctrl = daily[("users", "control")].cumsum()
    cum_users_trt = daily[("users", "treatment")].cumsum()
    cum_conv_ctrl = daily[("conversions", "control")].cumsum()
    cum_conv_trt = daily[("conversions", "treatment")].cumsum()

    cum_cr_ctrl = (cum_conv_ctrl / cum_users_ctrl) * 100
    cum_cr_trt = (cum_conv_trt / cum_users_trt) * 100
    daily_trt_share = (
        daily[("users", "treatment")]
        / (daily[("users", "control")] + daily[("users", "treatment")])
    ) * 100

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    # Top panel: Cumulative conversion rate
    ax1.plot(
        cum_cr_ctrl.index,
        cum_cr_ctrl,
        label="Control (old_page)",
        color=PALETTE["control"],
        linewidth=2.2,
    )
    ax1.plot(
        cum_cr_trt.index,
        cum_cr_trt,
        label="Treatment (new_page)",
        color=PALETTE["treatment"],
        linewidth=2.2,
    )
    ax1.set_ylabel("Cumulative Conversion Rate (%)")
    ax1.set_title("Experiment Stability: Cumulative Conversion Rate & Daily Traffic Split", fontsize=12, fontweight="bold", pad=12)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=2))
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Bottom panel: Daily treatment allocation %
    ax2.plot(
        daily_trt_share.index,
        daily_trt_share,
        color="#4a4a4a",
        marker="o",
        markersize=4,
        linewidth=1.5,
        label="Daily Treatment Share",
    )
    ax2.axhline(50.0, color="#c0392b", linestyle="--", linewidth=1.2, label="Expected 50.0% Split")
    ax2.set_ylim(47.5, 52.5)
    ax2.set_ylabel("Treatment Split (%)")
    ax2.set_xlabel("Experiment Date")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    out_path = FIGURES_DIR / "01_cumulative_conversion_and_srm.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_bayesian_posteriors(df: pd.DataFrame, n_sim: int = 100_000, seed: int = 42) -> Path:
    """
    Chart 2: Beta-Binomial Posterior Conversion Distributions & Lift Density.
    Visualizes uncertainty and probability of treatment beating control.
    """
    ctrl = df[df["group"] == "control"]["converted"]
    trt = df[df["group"] == "treatment"]["converted"]

    c_conv, c_n = int(ctrl.sum()), len(ctrl)
    t_conv, t_n = int(trt.sum()), len(trt)

    rng = np.random.default_rng(seed)
    ctrl_samples = rng.beta(1 + c_conv, 1 + (c_n - c_conv), size=n_sim) * 100
    trt_samples = rng.beta(1 + t_conv, 1 + (t_n - t_conv), size=n_sim) * 100
    lift_samples = trt_samples - ctrl_samples

    prob_trt_wins = np.mean(lift_samples > 0) * 100
    hdi_low, hdi_high = np.percentile(lift_samples, [2.5, 97.5])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Posterior densities of conversion rates
    x_grid = np.linspace(
        min(ctrl_samples.min(), trt_samples.min()) - 0.05,
        max(ctrl_samples.max(), trt_samples.max()) + 0.05,
        500,
    )
    ctrl_pdf = stats.beta.pdf(x_grid / 100, 1 + c_conv, 1 + (c_n - c_conv)) / 100
    trt_pdf = stats.beta.pdf(x_grid / 100, 1 + t_conv, 1 + (t_n - t_conv)) / 100

    ax1.plot(x_grid, ctrl_pdf, color=PALETTE["control"], linewidth=2.2, label=f"Control ({c_conv/c_n:.2%})")
    ax1.fill_between(x_grid, ctrl_pdf, color=PALETTE["control"], alpha=0.25)

    ax1.plot(x_grid, trt_pdf, color=PALETTE["treatment"], linewidth=2.2, label=f"Treatment ({t_conv/t_n:.2%})")
    ax1.fill_between(x_grid, trt_pdf, color=PALETTE["treatment"], alpha=0.25)

    ax1.set_title("Posterior Conversion Rate Distributions", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Conversion Rate (%)")
    ax1.set_ylabel("Posterior Density")
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=2))
    ax1.legend(frameon=True, facecolor="white")

    # Right panel: Posterior lift distribution (Treatment - Control)
    kde = stats.gaussian_kde(lift_samples)
    lift_grid = np.linspace(lift_samples.min(), lift_samples.max(), 400)
    lift_pdf = kde(lift_grid)

    ax2.plot(lift_grid, lift_pdf, color="#333333", linewidth=2)
    ax2.fill_between(
        lift_grid,
        lift_pdf,
        where=(lift_grid <= 0),
        color="#c0392b",
        alpha=0.3,
        label=f"Control Better ({100 - prob_trt_wins:.1f}%)",
    )
    ax2.fill_between(
        lift_grid,
        lift_pdf,
        where=(lift_grid > 0),
        color="#27ae60",
        alpha=0.35,
        label=f"Treatment Better ({prob_trt_wins:.1f}%)",
    )
    ax2.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax2.axvline(hdi_low, color="#555555", linestyle=":", linewidth=1.1, label=f"95% HDI [{hdi_low:.2f}%, {hdi_high:.2f}%]")
    ax2.axvline(hdi_high, color="#555555", linestyle=":", linewidth=1.1)

    ax2.set_title("Posterior Absolute Lift (Treatment - Control)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Absolute Conversion Lift (Percentage Points)")
    ax2.set_ylabel("Posterior Density")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    plt.tight_layout()
    out_path = FIGURES_DIR / "02_bayesian_posterior_lift.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_country_forest(df: pd.DataFrame, mde_abs_pct: float = 0.34) -> Path:
    """
    Chart 3: Forest Plot of Absolute Conversion Lift (95% CI) by Country & Overall.
    Compares segment lifts against 0% null effect and the +MDE decision threshold.
    """
    segments = []
    slices = [("Overall", df)] + [
        (f"Country: {c}", sub) for c, sub in sorted(df.groupby("country"), key=lambda x: -len(x[1]))
    ]

    for label, sub in slices:
        ctrl = sub[sub["group"] == "control"]["converted"]
        trt = sub[sub["group"] == "treatment"]["converted"]
        c_conv, c_n = int(ctrl.sum()), len(ctrl)
        t_conv, t_n = int(trt.sum()), len(trt)

        lift = ((t_conv / t_n) - (c_conv / c_n)) * 100
        ci_low, ci_high = confint_proportions_2indep(t_conv, t_n, c_conv, c_n, method="wald")
        segments.append({
            "label": f"{label}\n(n={len(sub):,})",
            "lift": lift,
            "ci_low": ci_low * 100,
            "ci_high": ci_high * 100,
        })

    seg_df = pd.DataFrame(segments).iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    ax.axvline(0.0, color="#333333", linestyle="-", linewidth=1.2, label="No Effect (0.00%)")
    ax.axvline(
        mde_abs_pct,
        color="#27ae60",
        linestyle="--",
        linewidth=1.3,
        label=f"Target MDE (+{mde_abs_pct:.2f}%)",
    )

    for idx, row in seg_df.iterrows():
        is_overall = row["label"].startswith("Overall")
        color = "#111111" if is_overall else PALETTE["control"]
        marker = "D" if is_overall else "o"

        ax.errorbar(
            x=row["lift"],
            y=idx,
            xerr=[[row["lift"] - row["ci_low"]], [row["ci_high"] - row["lift"]]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=4,
            markersize=7,
        )
        ax.text(
            row["lift"],
            idx + 0.16,
            f"{row['lift']:+.2f}% [{row['ci_low']:+.2f}%, {row['ci_high']:+.2f}%]",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if is_overall else "normal",
            color=color,
        )

    ax.set_yticks(range(len(seg_df)))
    ax.set_yticklabels(seg_df["label"], fontsize=9.5)
    ax.set_xlabel("Absolute Conversion Lift (Percentage Points, 95% CI)")
    ax.set_title("Segment Forest Plot: Treatment Lift Across Geographic Markets", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(-0.6, len(seg_df) - 0.3)
    ax.legend(loc="lower left", frameon=True, facecolor="white")

    plt.tight_layout()
    out_path = FIGURES_DIR / "03_country_lift_forest_plot.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_visualizations() -> None:
    df_clean, _ = load_and_clean_data(
        str(RAW_DIR / "ab_data.csv"),
        str(RAW_DIR / "countries.csv"),
    )
    p1 = plot_cumulative_trends(df_clean)
    p2 = plot_bayesian_posteriors(df_clean)
    p3 = plot_country_forest(df_clean, mde_abs_pct=0.34)
    print("Generated charts:")
    for path in (p1, p2, p3):
        print(f" - {path}")


if __name__ == "__main__":
    generate_all_visualizations()