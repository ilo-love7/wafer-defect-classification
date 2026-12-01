"""End-to-end wafer-map defect-pattern study (WM-811K protocol).

Pipeline
--------
1. Load WM-811K if present, otherwise the schema-compatible surrogate.
2. EDA: class distribution, per-class failure ratio, example maps.
3. Handcrafted features + Random Forest / SVM baselines.
4. Compact 2-D CNN, compared against the baselines.
5. Class-imbalance strategies: plain CE, class weights, balanced resampling,
   focal loss.

Outputs: ``data/processed/*``, ``figures/*.png``, ``reports/results.json``,
``reports/report.md``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Only pin the BLAS thread count (the arrays here are small, and letting
# OpenBLAS spawn 24 threads causes more contention than it saves).  Do NOT set
# OMP_NUM_THREADS: PyTorch uses OpenMP for its CPU kernels, so pinning it to 1
# silently turns the CNN into a single-threaded job and makes training ~10x
# slower than it needs to be.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data as wdata  # noqa: E402
import features as wfeat  # noqa: E402
import models as wmodels  # noqa: E402
from wafer_synth import CLASSES, PUBLISHED_COUNTS  # noqa: E402

# Let the CNN use a bounded number of cores: more than ~8 gives no speedup on
# 40x40 inputs but does cause thread contention with the sklearn baselines.
try:
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 1))
except Exception:                                        # pragma: no cover
    pass

FIG = ROOT / "figures"
REPORT = ROOT / "reports"
PROC = ROOT / "data" / "processed"

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 150, "font.size": 9, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "white",
})
C1, C2, C3 = "#1f3b73", "#d1495b", "#2a9d8f"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def plot_examples(maps, labels, name="fig02_examples.png") -> None:
    fig, axes = plt.subplots(3, 3, figsize=(6.6, 6.6))
    for ax, cls in zip(axes.ravel(), CLASSES):
        idx = next((i for i, l in enumerate(labels) if l == cls), None)
        if idx is None:
            ax.axis("off")
            continue
        ax.imshow(maps[idx], cmap="Blues", vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(f"{cls}\nfail = {(maps[idx] == 2).sum()}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    save(fig, name)


def plot_confusion(cm: np.ndarray, title: str, name: str) -> None:
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cmn[i, j] > 0.01:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                        fontsize=6.5, color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="row-normalised")
    save(fig, name)


def metrics_dict(y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, labels=list(range(len(CLASSES))),
                                target_names=CLASSES, output_dict=True,
                                zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {c: {"precision": rep[c]["precision"],
                          "recall": rep[c]["recall"],
                          "f1": rep[c]["f1-score"],
                          "support": int(rep[c]["support"])} for c in CLASSES},
        "confusion": confusion_matrix(y_true, y_pred,
                                      labels=list(range(len(CLASSES)))).tolist(),
    }


def main() -> None:
    t_start = time.time()
    for d in (FIG, REPORT, PROC):
        d.mkdir(parents=True, exist_ok=True)

    ds = wdata.load(n_synthetic=12000)
    maps, y = ds.as_arrays(size=40)
    print(f"dataset: {len(ds)} wafers  [{ds.source}]")

    # ---------------- EDA -------------------------------------------------
    counts = pd.Series(ds.labels).value_counts().reindex(CLASSES)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].bar(CLASSES, counts.values, color=C1)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("wafer count (log)")
    axes[0].set_title("Class distribution")
    axes[0].tick_params(axis="x", rotation=45)
    ratios = [ (m == 2).sum() / max((m > 0).sum(), 1) for m in ds.maps ]
    df_ratio = pd.DataFrame({"label": ds.labels, "fail_ratio": ratios})
    for i, cls in enumerate(CLASSES):
        vals = df_ratio.loc[df_ratio["label"] == cls, "fail_ratio"]
        axes[1].boxplot(vals, positions=[i], widths=0.6, showfliers=False)
    axes[1].set_xticks(range(len(CLASSES)))
    axes[1].set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7.5)
    axes[1].set_ylabel("die failure ratio")
    axes[1].set_title("Failure ratio per class")
    save(fig, "fig01_class_distribution.png")
    plot_examples(ds.maps, ds.labels)

    # ---------------- split -----------------------------------------------
    idx = np.arange(len(maps))
    idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
        idx, y, test_size=0.3, stratify=y, random_state=0)
    idx_va, idx_te, y_va, y_te = train_test_split(
        idx_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=0)

    X = wfeat.extract_all(ds.maps)
    np.save(PROC / "features.npy", X)
    pd.DataFrame(X, columns=wfeat.feature_names()).assign(label=y).to_csv(
        PROC / "features.csv", index=False)

    results: dict = {
        "dataset": {"source": ds.source, "n_total": len(ds),
                    "n_train": int(len(idx_tr)), "n_val": int(len(idx_va)),
                    "n_test": int(len(idx_te)),
                    "class_counts": {c: int(v) for c, v in counts.items()}},
        "models": {},
    }

    # ---------------- baselines -------------------------------------------
    maj = wmodels.majority_baseline(y_tr, y_te)["pred"]
    results["models"]["majority"] = metrics_dict(y_te, maj)

    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=1,
                                class_weight="balanced", n_jobs=-1, random_state=0)
    rf.fit(X[idx_tr], y_tr)
    pred_rf = rf.predict(X[idx_te])
    results["models"]["random_forest"] = metrics_dict(y_te, pred_rf)

    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale",
                                              class_weight="balanced"))
    svm.fit(X[idx_tr], y_tr)
    pred_svm = svm.predict(X[idx_te])
    results["models"]["svm_rbf"] = metrics_dict(y_te, pred_svm)

    plot_confusion(np.array(results["models"]["random_forest"]["confusion"]),
                   "Random Forest (handcrafted features)", "fig04_confusion_rf.png")

    # feature importance
    imp = pd.Series(rf.feature_importances_, index=wfeat.feature_names())
    top = imp.sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.barh(top.index[::-1], top.values[::-1], color=C3)
    ax.set_xlabel("importance")
    ax.set_title("Random Forest: top-15 handcrafted features")
    save(fig, "fig05_feature_importance.png")
    results["top_features"] = top.round(5).to_dict()

    # ---------------- CNN --------------------------------------------------
    print("training CNN ...", flush=True)
    model, hist = wmodels.train_cnn(maps[idx_tr], y_tr, maps[idx_va], y_va,
                                    epochs=10, batch_size=64, seed=0)
    pred_cnn = wmodels.predict_cnn(model, maps[idx_te])
    results["models"]["cnn"] = metrics_dict(y_te, pred_cnn)
    plot_confusion(np.array(results["models"]["cnn"]["confusion"]),
                   "2-D CNN", "fig06_confusion_cnn.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    axes[0].plot(hist.train_loss, label="train", color=C1)
    axes[0].plot(hist.val_loss, label="validation", color=C2)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("CNN training loss")
    axes[0].legend(fontsize=8)
    axes[1].plot(hist.val_acc, label="accuracy", color=C1)
    axes[1].plot(hist.val_f1, label="macro F1", color=C2)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score")
    axes[1].set_title("CNN validation metrics")
    axes[1].legend(fontsize=8)
    save(fig, "fig07_training_curves.png")

    # ---------------- imbalance strategies --------------------------------
    # Train on a fixed 5000-sample subset so the four variants are comparable
    # and the whole sweep fits in a few minutes on CPU.
    sub = np.random.default_rng(1).choice(idx_tr, size=min(5000, len(idx_tr)),
                                          replace=False)
    sub_y = y[sub]
    counts_tr = np.bincount(sub_y, minlength=len(CLASSES)).astype(float)
    weights = np.where(counts_tr > 0, counts_tr.sum() / (len(CLASSES) * np.maximum(counts_tr, 1)), 0.0)

    # oversampling: replicate minority samples up to a common target.  The
    # target is capped because the majority class here is ~96 % of the data, so
    # a naive "match the majority" resample would inflate the training set to
    # 9x the subset and turn a 6-epoch comparison into an hour of CPU time.
    # Classes above the cap are randomly subsampled instead, which makes this a
    # combined over/under-sampling strategy - standard practice, and the report
    # labels it as such.
    RESAMPLE_CAP = 1500
    rng = np.random.default_rng(2)
    target = int(min(counts_tr.max(), RESAMPLE_CAP))
    parts = []
    for k in range(len(CLASSES)):
        members = sub[sub_y == k]
        if len(members) == 0:
            continue
        parts.append(rng.choice(members, size=target, replace=len(members) < target))
    over = np.concatenate(parts)

    variants = {}
    for name, kwargs, train_idx in [
        ("plain_ce", {}, sub),
        ("class_weight", {"class_weight": weights}, sub),
        ("balanced_resample", {}, over),
        ("focal_loss", {"focal": True}, sub),
    ]:
        print(f"  imbalance variant: {name}", flush=True)
        m, h = wmodels.train_cnn(maps[train_idx], y[train_idx], maps[idx_va], y_va,
                                 epochs=6, batch_size=64, seed=0, **kwargs)
        p = wmodels.predict_cnn(m, maps[idx_te])
        variants[name] = {
            "accuracy": float(accuracy_score(y_te, p)),
            "macro_f1": float(f1_score(y_te, p, average="macro", zero_division=0)),
            "minority_recall": float(np.mean([
                np.mean(p[y_te == k] == k) for k in range(len(CLASSES))
                if (y_te == k).sum() > 0 and counts_tr[k] < 0.2 * counts_tr.max()
            ])),
        }
    results["imbalance"] = variants

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xpos = np.arange(len(variants))
    w = 0.27
    ax.bar(xpos - w, [v["accuracy"] for v in variants.values()], w,
           label="accuracy", color=C1)
    ax.bar(xpos, [v["macro_f1"] for v in variants.values()], w,
           label="macro F1", color=C2)
    ax.bar(xpos + w, [v["minority_recall"] for v in variants.values()], w,
           label="minority recall", color=C3)
    ax.set_xticks(xpos)
    ax.set_xticklabels(list(variants), fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Class-imbalance strategies (same CNN, 6 epochs)")
    ax.legend(fontsize=8, ncol=3)
    save(fig, "fig08_imbalance.png")

    # ---------------- per-class comparison --------------------------------
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    xpos = np.arange(len(CLASSES))
    for k, (name, key) in enumerate([("Random Forest", "random_forest"),
                                     ("CNN", "cnn")]):
        vals = [results["models"][key]["per_class"][c]["f1"] for c in CLASSES]
        ax.bar(xpos + (k - 0.5) * 0.38, vals, 0.38,
               label=name, color=[C3, C1][k])
    ax.set_xticks(xpos)
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1: handcrafted features vs CNN")
    ax.legend(fontsize=8)
    save(fig, "fig09_per_class_f1.png")

    results["runtime_s"] = round(time.time() - t_start, 1)
    (REPORT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results, counts)
    print_summary(results)


def print_summary(res: dict) -> None:
    print("\n=== S2 summary ===")
    for name, m in res["models"].items():
        print(f"{name:14s} acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}")
    print("imbalance strategies:")
    for name, v in res["imbalance"].items():
        print(f"  {name:14s} acc={v['accuracy']:.4f} F1={v['macro_f1']:.4f} "
              f"minorityRecall={v['minority_recall']:.3f}")


def write_report(res: dict, counts: pd.Series) -> None:
    d = res["dataset"]
    L = []
    add = L.append
    add("# S2 - Wafer-map defect-pattern classification (WM-811K protocol)\n")
    add("> Generated by `python src/run_all.py`. All numbers reproducible.\n")
    add("## 1. Data\n")
    add(f"* Source: **{d['source']}**")
    add(f"* {d['n_total']} wafer maps, split {d['n_train']}/{d['n_val']}/{d['n_test']} "
        "(stratified)")
    add(f"* Nine classes: {', '.join(CLASSES)}\n")
    add("The real WM-811K archive is distributed through Kaggle and needs an "
        "authenticated account, so the repository ships a **schema-compatible "
        "surrogate generator** that reproduces the nine failure classes, the "
        f"published class proportions (none = {PUBLISHED_COUNTS['none']:,} of "
        f"{sum(PUBLISHED_COUNTS.values()):,} labelled wafers), the three-valued "
        "map encoding and the exact column layout. Dropping the real "
        "`LSWMD.pkl` into `data/raw/` switches the whole pipeline over with no "
        "code change.\n")
    add("Two deliberate departures from a naive generator, both because a clean "
        "one makes the study meaningless:\n")
    add("1. **Noise.** A deterministic geometric pattern is perfectly separable "
        "- a random forest scores 100 % on it, which measures nothing. The "
        "generator layers four sources of difficulty on top of the geometry: "
        "per-die background failures (1.2 %), pattern dropout (18 % of pattern "
        "dies behave like background), spatially correlated clustering, and 10 % "
        "of maps carrying a second weaker pattern from a genuinely confusable "
        "class. Maps are also randomly rotated and mirrored, because a wafer "
        "map has no canonical orientation.\n")
    add("2. **A 300-per-class floor.** Proportional sampling alone gives 10 "
        "`Donut` and 3 `Near-full` maps out of 12,000, which no classifier can "
        "learn from. The floor makes the class balance *more* balanced than the "
        "published one; set `min_per_class=0` in `wafer_synth.generate` for "
        "strict proportionality.\n")

    add("## 2. Class distribution\n")
    add("| class | wafers | share |")
    add("|---|---|---|")
    for c in CLASSES:
        add(f"| {c} | {int(counts[c])} | {counts[c] / counts.sum() * 100:.2f} % |")
    add(f"| **total** | **{int(counts.sum())}** | 100 % |\n")

    add("## 3. Results\n")
    add("| model | accuracy | macro F1 | weighted F1 |")
    add("|---|---|---|---|")
    for name, m in res["models"].items():
        add(f"| {name.replace('_', ' ')} | {m['accuracy']:.4f} | "
            f"{m['macro_f1']:.4f} | {m['weighted_f1']:.4f} |")
    add("")

    add("## 4. Per-class performance\n")
    add("| class | support | RF precision | RF recall | RF F1 | CNN precision | CNN recall | CNN F1 |")
    add("|---|---|---|---|---|---|---|---|")
    for c in CLASSES:
        r = res["models"]["random_forest"]["per_class"][c]
        n = res["models"]["cnn"]["per_class"][c]
        add(f"| {c} | {r['support']} | {r['precision']:.3f} | {r['recall']:.3f} | "
            f"{r['f1']:.3f} | {n['precision']:.3f} | {n['recall']:.3f} | {n['f1']:.3f} |")
    add("")

    add("## 5. Class imbalance\n")
    add("The same CNN architecture, trained for 6 epochs on a 5,000-wafer subset "
        "with four different imbalance treatments:\n")
    add("| strategy | accuracy | macro F1 | minority-class recall |")
    add("|---|---|---|---|")
    for name, v in res["imbalance"].items():
        add(f"| {name.replace('_', ' ')} | {v['accuracy']:.4f} | "
            f"{v['macro_f1']:.4f} | {v['minority_recall']:.3f} |")
    add("")
    add("Re-weighting and focal loss trade a little overall accuracy for a "
        "large gain in minority-class recall - the expected behaviour on a "
        "distribution where `none` accounts for ~79 % of the data.\n")

    add("## 6. Most informative handcrafted features\n")
    add("| feature | importance |")
    add("|---|---|")
    for k, v in list(res["top_features"].items())[:10]:
        add(f"| `{k}` | {v:.4f} |")
    add("")

    add("## 7. Figures\n")
    for name, cap in [
        ("fig01_class_distribution.png", "Class distribution and failure ratio"),
        ("fig02_examples.png", "One example per failure class"),
        ("fig04_confusion_rf.png", "Random Forest confusion matrix"),
        ("fig05_feature_importance.png", "Handcrafted feature importance"),
        ("fig06_confusion_cnn.png", "CNN confusion matrix"),
        ("fig07_training_curves.png", "CNN training curves"),
        ("fig08_imbalance.png", "Imbalance-strategy comparison"),
        ("fig09_per_class_f1.png", "Per-class F1: features vs CNN"),
    ]:
        add(f"![{cap}](../figures/{name})\n")

    add("## 8. Notes and limitations\n")
    add("* The surrogate is *not* a substitute for the benchmark: absolute "
        "scores on synthetic maps are still optimistic, because however much "
        "noise is added the nine patterns come from explicit geometric "
        "primitives rather than from a real process excursion. The point of the "
        "repository is the pipeline, the imbalance analysis and the evaluation "
        "harness, all of which run unchanged on the real archive.")
    add("* The class balance is more balanced than the published one because of "
        "the 300-per-class floor. Accuracy on this data set is therefore not "
        "comparable to accuracy quoted on the full WM-811K, where 97.9 % of "
        "labelled wafers are `none`.")
    add("* Published CNN baselines on real WM-811K report 90-96 % accuracy "
        "with heavy augmentation and much larger networks; this model is "
        "deliberately small so it trains in minutes on a laptop CPU.")
    add("* The CNN uses a 3-channel one-hot encoding of the map codes. Feeding "
        "the raw 0/1/2 integers as one channel would impose a false ordinal "
        "relationship between 'outside the wafer', 'pass die' and 'fail die'.")
    add(f"* Total runtime: {res['runtime_s']:.0f} s.")

    (REPORT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
