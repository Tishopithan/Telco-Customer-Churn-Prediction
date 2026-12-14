"""Model building, tuning, evaluation, fairness audit and explainability.

Three classifiers (KNN, Logistic Regression, Random Forest) are each run under
four experimental settings, a 2 x 2 design that covers both readings of
"both model experimental settings":

    S1  default hyper-parameters, no imbalance handling   (baseline)
    S2  default hyper-parameters, SMOTE                    (imbalance only)
    S3  tuned hyper-parameters,   no imbalance handling   (tuning only)
    S4  tuned hyper-parameters,   SMOTE                    (final)

Pair S1 vs S3 isolates the effect of tuning; S1 vs S2 isolates the effect of
imbalance handling; S4 combines both.

Run:  python src/modelling.py
Outputs: results/*.csv, results/*.json, figures/model_*.png
"""
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate)
from sklearn.neighbors import KNeighborsClassifier

from data_prep import RANDOM_STATE, ROOT, clean, load_raw, make_preprocessor, split

warnings.filterwarnings("ignore", category=FutureWarning)
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"f1": "f1", "recall": "recall", "precision": "precision",
           "roc_auc": "roc_auc", "accuracy": "accuracy"}
COLORS = {"KNN": "#4C72B0", "LogReg": "#DD8452", "RandomForest": "#55A868"}

MODELS = {
    "KNN": KNeighborsClassifier(),
    "LogReg": LogisticRegression(solver="saga", max_iter=5000,
                                 random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
}
GRIDS = {
    "KNN": {"clf__n_neighbors": [5, 11, 15, 21, 31, 41, 51, 61],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2]},
    "LogReg": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
               "clf__l1_ratio": [0.0, 0.5, 1.0]},   # 0 = L2, 1 = L1
    "RandomForest": {"clf__n_estimators": [200, 400],
                     "clf__max_depth": [6, 10, 14, None],
                     "clf__min_samples_leaf": [1, 5, 10],
                     "clf__max_features": ["sqrt", 0.3]},
}
SETTINGS = {  # name: (tuned, smote)
    "S1 default / no SMOTE": (False, False),
    "S2 default / SMOTE": (False, True),
    "S3 tuned / no SMOTE": (True, False),
    "S4 tuned / SMOTE": (True, True),
}


def build_pipeline(X, model, smote):
    steps = [("prep", make_preprocessor(X))]
    if smote:  # inside the pipeline -> applied to training folds only
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("clf", clone(model)))
    return Pipeline(steps)


def test_metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def bootstrap_ci(y, pred, prob, n=1000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob)
    f1s, aucs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        f1s.append(f1_score(y[i], pred[i]))
        aucs.append(roc_auc_score(y[i], prob[i]))
    q = lambda a: [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]
    return {"f1_95ci": q(f1s), "roc_auc_95ci": q(aucs)}


def group_metrics(y, pred, groups):
    rows = []
    for col in groups.columns:
        for level, idx in groups.groupby(col).groups.items():
            yt, yp = y.loc[idx], pred.loc[idx]
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            rows.append({"attribute": col, "group": level, "n": len(idx),
                         "actual_churn_rate": yt.mean(), "flagged_rate": yp.mean(),
                         "recall_TPR": tp / (tp + fn), "FPR": fp / (fp + tn),
                         "precision": tp / (tp + fp) if tp + fp else np.nan})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    df = clean(load_raw())
    X_tr, X_te, y_tr, y_te, s_tr, s_te = split(df)
    print(f"train {X_tr.shape}, test {X_te.shape}, "
          f"train churn {y_tr.mean():.3f}, test churn {y_te.mean():.3f}")

    rows, fitted, best_params, preds = [], {}, {}, {}
    for setting, (tuned, smote) in SETTINGS.items():
        for name, model in MODELS.items():
            pipe = build_pipeline(X_tr, model, smote)
            if tuned:
                gs = GridSearchCV(pipe, GRIDS[name], scoring=SCORING, refit="f1",
                                  cv=CV, n_jobs=-1)
                gs.fit(X_tr, y_tr)
                est = gs.best_estimator_
                cvr = pd.DataFrame(gs.cv_results_).iloc[gs.best_index_]
                cv_stats = {f"cv_{m}": cvr[f"mean_test_{m}"] for m in SCORING}
                cv_stats["cv_f1_sd"] = cvr["std_test_f1"]
                best_params[f"{name} | {setting}"] = {k.replace("clf__", ""): v
                                                      for k, v in gs.best_params_.items()}
            else:
                cvr = cross_validate(pipe, X_tr, y_tr, cv=CV, scoring=SCORING, n_jobs=-1)
                cv_stats = {f"cv_{m}": cvr[f"test_{m}"].mean() for m in SCORING}
                cv_stats["cv_f1_sd"] = cvr["test_f1"].std()
                est = pipe.fit(X_tr, y_tr)
            prob = est.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            m = test_metrics(y_te, pred, prob)
            rows.append({"setting": setting, "model": name, **cv_stats, **m})
            fitted[(setting, name)] = est
            preds[(setting, name)] = (pred, prob)
            print(f"{setting:24s} {name:13s} F1={m['f1']:.3f} Rec={m['recall']:.3f} "
                  f"AUC={m['roc_auc']:.3f}  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.round(4).to_csv(RES / "model_comparison.csv", index=False)
    with open(RES / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)

    final = "S4 tuned / SMOTE"
    ci = {n: bootstrap_ci(y_te, *preds[(final, n)]) for n in MODELS}
    with open(RES / "bootstrap_ci_S4.json", "w") as f:
        json.dump(ci, f, indent=2)

    # ---------- Figures ----------
    # Metric comparison across settings
    long = res.melt(id_vars=["setting", "model"], value_vars=["f1", "recall", "roc_auc", "accuracy"],
                    var_name="metric", value_name="score")
    g = sns.catplot(data=long, x="setting", y="score", hue="model", col="metric", kind="bar",
                    palette=COLORS, height=3.6, aspect=1.05, col_wrap=4)
    g.set_xticklabels(["S1", "S2", "S3", "S4"])
    g.set(ylim=(0.4, 1.0))
    g.figure.suptitle("Test-set performance of each model under the four experimental settings", y=1.04)
    g.figure.savefig(FIG / "model_01_settings_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(g.figure)

    # ROC curves: S1 (dashed) vs S4 (solid)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for n in MODELS:
        for s, ls in (("S1 default / no SMOTE", "--"), (final, "-")):
            fpr, tpr, _ = roc_curve(y_te, preds[(s, n)][1])
            auc = res.query("setting == @s and model == @n")["roc_auc"].item()
            ax.plot(fpr, tpr, ls=ls, c=COLORS[n], label=f"{n} {s[:2]} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], c="grey", lw=.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves on the test set")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "model_02_roc_curves.png", dpi=150)
    plt.close(fig)

    # Confusion matrices: S1 vs S4
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    for r, s in enumerate(("S1 default / no SMOTE", final)):
        for c, n in enumerate(MODELS):
            cm = confusion_matrix(y_te, preds[(s, n)][0])
            sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap="Blues", ax=axes[r, c],
                        xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
            axes[r, c].set_title(f"{n} — {s[:2]}")
            axes[r, c].set_xlabel("Predicted")
            axes[r, c].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIG / "model_03_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # ---------- Explainability ----------
    best_name = res.query("setting == @final").sort_values("f1", ascending=False)["model"].iloc[0]
    expl = {}
    for n in ("LogReg", "RandomForest"):
        pi = permutation_importance(fitted[(final, n)], X_te, y_te, scoring="roc_auc",
                                    n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
        expl[n] = pd.Series(pi.importances_mean, index=X_te.columns).sort_values(ascending=False)
    imp = pd.DataFrame(expl)
    imp.round(4).to_csv(RES / "permutation_importance_S4.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.sort_values("RandomForest").plot.barh(ax=ax, color=[COLORS["LogReg"], COLORS["RandomForest"]])
    ax.set_xlabel("Mean drop in test ROC-AUC when the attribute is shuffled")
    ax.set_title("Permutation importance (S4 models)")
    fig.tight_layout()
    fig.savefig(FIG / "model_04_permutation_importance.png", dpi=150)
    plt.close(fig)

    lr = fitted[(final, "LogReg")]
    names = lr.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
    coef.round(4).to_csv(RES / "logreg_coefficients_S4.csv")

    # ---------- Fairness audit ----------
    fair = []
    for n in MODELS:
        gm = group_metrics(y_te, pd.Series(preds[(final, n)][0], index=y_te.index), s_te)
        gm.insert(0, "model", n)
        fair.append(gm)
    fair = pd.concat(fair)
    fair.round(4).to_csv(RES / "fairness_S4.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric in zip(axes, ("recall_TPR", "FPR")):
        d = fair.assign(grp=fair.attribute + "=" + fair.group.astype(str))
        sns.barplot(data=d, x="grp", y=metric, hue="model", palette=COLORS, ax=ax)
        ax.set_xlabel("")
        ax.set_title(f"{metric} by group (S4)")
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "model_05_fairness.png", dpi=150)
    plt.close(fig)

    # Sensitivity check: does adding gender back change performance?
    X2_tr, X2_te, *_ = split(df, drop_cols=())
    sens = {}
    for n in MODELS:
        p = build_pipeline(X2_tr, MODELS[n], smote=True)
        p.set_params(**{f"clf__{k}": v for k, v in best_params[f"{n} | {final}"].items()})
        p.fit(X2_tr, y_tr)
        pr = p.predict_proba(X2_te)[:, 1]
        sens[n] = {"f1_with_gender": f1_score(y_te, (pr >= .5).astype(int)),
                   "auc_with_gender": roc_auc_score(y_te, pr),
                   "f1_without_gender": res.query("setting == @final and model == @n")["f1"].item(),
                   "auc_without_gender": res.query("setting == @final and model == @n")["roc_auc"].item()}
    with open(RES / "gender_sensitivity.json", "w") as f:
        json.dump(sens, f, indent=2)

    print("\nBest S4 model by F1:", best_name)
    print(res[["setting", "model", "cv_f1", "cv_f1_sd", "accuracy", "precision", "recall",
               "f1", "roc_auc", "pr_auc"]].round(3).to_string(index=False))
    print(json.dumps(best_params, indent=1, default=str))
    print(json.dumps(ci, indent=1))
    print(imp.round(4).to_string())
    print(coef.round(3).to_string())
    print(fair.round(3).to_string(index=False))
    print(json.dumps(sens, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
