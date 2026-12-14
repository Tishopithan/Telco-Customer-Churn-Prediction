"""Exploratory data analysis: produces every EDA figure and summary table.

Run:  python src/eda.py
Outputs: figures/eda_*.png, results/eda_summary.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu

from data_prep import ROOT, NUMERIC, clean, load_raw

FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
PAL = {0: "#4C72B0", 1: "#DD8452"}
LBL = {0: "Stayed", 1: "Churned"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


def cramers_v(x, y):
    tab = pd.crosstab(x, y)
    chi2 = chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    r, k = tab.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def main():
    raw = load_raw()
    df = clean(raw)
    summary = {"rows": int(raw.shape[0]), "cols": int(raw.shape[1]),
               "blank_totalcharges": int((raw["TotalCharges"].str.strip() == "").sum()),
               "duplicate_rows": int(raw.duplicated().sum())}

    # 1. Class balance
    counts = df["Churn"].value_counts().sort_index()
    summary["class_counts"] = {LBL[k]: int(v) for k, v in counts.items()}
    summary["churn_rate"] = float(df["Churn"].mean())
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.bar([LBL[0], LBL[1]], counts.values, color=[PAL[0], PAL[1]])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 60,
                f"{v:,} ({v / counts.sum():.1%})", ha="center")
    ax.set_ylabel("Customers")
    ax.set_title("Class balance of the target (Churn)")
    ax.set_ylim(0, counts.max() * 1.15)
    save(fig, "eda_01_class_balance")

    # 2. Numeric distributions by churn
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col in zip(axes, NUMERIC):
        for k in (0, 1):
            sns.histplot(df.loc[df.Churn == k, col], ax=ax, stat="density",
                         bins=30, color=PAL[k], alpha=.55, label=LBL[k])
        ax.set_title(col)
    axes[0].legend()
    fig.suptitle("Distribution of numeric attributes by churn status", y=1.02)
    save(fig, "eda_02_numeric_distributions")
    summary["numeric_describe"] = df[NUMERIC].describe().round(2).to_dict()
    summary["numeric_medians_by_churn"] = (df.groupby("Churn")[NUMERIC].median()
                                           .rename(index=LBL).round(2).to_dict())
    summary["skew"] = df[NUMERIC].skew().round(3).to_dict()
    summary["mannwhitney_p"] = {c: float(mannwhitneyu(df.loc[df.Churn == 1, c],
                                                      df.loc[df.Churn == 0, c]).pvalue)
                                for c in NUMERIC}

    # 3. Churn rate by contract type
    rate = df.groupby("Contract")["Churn"].agg(["mean", "size"])
    rate = rate.loc[["Month-to-month", "One year", "Two year"]]
    summary["churn_by_contract"] = rate.round(4).to_dict(orient="index")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.bar(rate.index, rate["mean"], color=PAL[1])
    for b, (m, n) in zip(bars, rate.values):
        ax.text(b.get_x() + b.get_width() / 2, m + .01, f"{m:.1%}\n(n={int(n):,})",
                ha="center", va="bottom")
    ax.axhline(df.Churn.mean(), ls="--", c="grey", label="Overall churn rate")
    ax.set_ylim(0, .55)
    ax.set_ylabel("Churn rate")
    ax.set_title("Churn rate by contract type")
    ax.legend()
    save(fig, "eda_03_churn_by_contract")

    # 4. Churn rate by tenure band
    bins = [-1, 6, 12, 24, 36, 48, 60, 72]
    labels = ["0-6", "7-12", "13-24", "25-36", "37-48", "49-60", "61-72"]
    df["tenure_band"] = pd.cut(df.tenure, bins=bins, labels=labels)
    tb = df.groupby("tenure_band", observed=True)["Churn"].agg(["mean", "size"])
    summary["churn_by_tenure_band"] = tb.round(4).to_dict(orient="index")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(tb.index.astype(str), tb["mean"], marker="o", color=PAL[1])
    for i, m in enumerate(tb["mean"]):
        ax.text(i, m + .015, f"{m:.0%}", ha="center")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Churn rate")
    ax.set_ylim(0, .65)
    ax.set_title("Churn rate falls sharply with tenure")
    save(fig, "eda_04_churn_by_tenure")

    # 5. Monthly charges by churn, split by contract
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sns.boxplot(data=df, x="Contract", y="MonthlyCharges", hue=df.Churn.map(LBL),
                palette=[PAL[0], PAL[1]], ax=ax,
                order=["Month-to-month", "One year", "Two year"])
    ax.set_title("Monthly charges by contract and churn status")
    ax.legend(title="")
    save(fig, "eda_05_monthly_by_contract")
    mc = pd.cut(df.MonthlyCharges, [0, 35, 70, 90, 120],
                labels=["<35", "35-70", "70-90", ">90"])
    summary["churn_by_monthly_band"] = df.groupby(mc, observed=True)["Churn"].mean().round(4).to_dict()

    # 6. Churn rate for every categorical attribute
    cats = [c for c in df.columns
            if c not in ("Churn", "tenure_band") and c not in NUMERIC]
    n = len(cats)
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(15, 3 * np.ceil(n / ncol)))
    rates = {}
    for ax, c in zip(axes.flat, cats):
        r = df.groupby(c)["Churn"].mean().sort_values(ascending=False)
        rates[c] = r.round(4).to_dict()
        ax.barh(r.index.astype(str), r.values, color=PAL[1])
        ax.axvline(df.Churn.mean(), ls="--", c="grey")
        ax.set_xlim(0, .5)
        ax.set_title(c, fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Churn rate by level of each categorical attribute (dashed = overall rate)", y=1.0)
    save(fig, "eda_06_categorical_churn_rates")
    summary["churn_rate_by_category"] = rates

    # 7. Association with churn: Cramer's V (categorical) and point-biserial (numeric)
    assoc = {c: cramers_v(df[c], df.Churn) for c in cats}
    for c in NUMERIC:
        assoc[c] = abs(float(np.corrcoef(df[c], df.Churn)[0, 1]))
    assoc = dict(sorted(assoc.items(), key=lambda kv: kv[1], reverse=True))
    summary["association_with_churn"] = {k: round(v, 3) for k, v in assoc.items()}
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(list(assoc)[::-1], list(assoc.values())[::-1], color=PAL[0])
    ax.set_xlabel("Strength of association with Churn")
    ax.set_title("Cramér's V (categorical) / |Pearson r| (numeric)")
    save(fig, "eda_07_association_with_churn")

    # 8. Correlation heatmap of numeric + binary-encoded attributes
    enc = pd.get_dummies(df.drop(columns=["tenure_band"]), drop_first=True, dtype=float)
    corr = enc.corr()
    summary["corr_tenure_totalcharges"] = round(float(corr.loc["tenure", "TotalCharges"]), 3)
    summary["corr_monthly_totalcharges"] = round(float(corr.loc["MonthlyCharges", "TotalCharges"]), 3)
    summary["corr_fiber_monthly"] = round(float(corr.loc["InternetService_Fiber optic", "MonthlyCharges"]), 3)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                cbar_kws={"shrink": .6}, xticklabels=True, yticklabels=True)
    ax.tick_params(labelsize=7)
    ax.set_title("Pearson correlation matrix (numeric + one-hot encoded attributes)")
    save(fig, "eda_08_correlation_heatmap")

    with open(RES / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
