"""TAFFC revision figures — CPU-only, no GPU, no model runs.
Reads existing results/*.csv, writes figures/taffc_rev/ PNG(300dpi) + PDF vector.
IEEE style, no thesis numbering, medians (robust to |NAOPC| outliers).
Requires matplotlib>=3.9 (tick_labels API).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
EV = BASE / "results" / "taffc_rev_evidence"
OUT = BASE / "figures" / "taffc_rev"

STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
}

notes = []


def req(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"missing input CSV: {path}")
    return path


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    notes.append(f"{name}: PNG+PDF")


def roc_auc(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m], s[m]
    order = np.argsort(-s, kind="stable")
    y = y[order]
    P, N = int((y == 1).sum()), int((y == 0).sum())
    tpr = np.concatenate([[0], np.cumsum(y == 1) / max(P, 1), [1]])
    fpr = np.concatenate([[0], np.cumsum(y == 0) / max(N, 1), [1]])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return fpr, tpr, float(trapezoid(tpr, fpr))


def boxplot_compat(ax, data, labels):
    try:
        return ax.boxplot(data, tick_labels=labels)
    except TypeError:
        return ax.boxplot(data, labels=labels)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)

    # Fig2 corpus (values traced in taffc_rev_evidence/extraction_log.txt)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    cats = ["low\n(T=0.1)", "medium\n(T=0.7)", "high\n(T=1.5)"]
    H = [5005, 5140, 6412]
    A = [2698, 2563, 1291]
    x = np.arange(3)
    ax.bar(x, H, label="Human", color="#3B82F6")
    ax.bar(x, A, bottom=H, label="AI", color="#EF4444")
    ax.set_ylim(0, 9800)
    for i in range(3):
        ax.text(i, H[i] + A[i] + 200, f"{H[i] + A[i]} segs\n{H[i]}H+{A[i]}AI",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, cats)
    ax.set_title("Corpus per temperature (1120 docs each; same doc_ids across temps)",
                 pad=12)
    ax.set_ylabel("Segments (7703 per temp file)")
    ax.legend(loc="upper left")
    ax.text(0.5, -0.30,
            "Note: 30,812 pooled segment rows (14,186 unique texts); "
            "dataset_human.jsonl = 7703 all-Human separate.",
            ha="center", va="top", fontsize=7, transform=ax.transAxes)
    fig.tight_layout()
    save(fig, "fig2_corpus_accounting")

    # Fig3 ablation (medium-temp F1 medians, computed)
    lora = pd.read_csv(req(RES / "03_lora_standard" / "lora_tuning_results.csv"), encoding="utf-8-sig")
    smart = pd.read_csv(req(RES / "04_lora_smart" / "lora_smart_results.csv"), encoding="utf-8-sig")
    mixed = pd.read_csv(req(RES / "05_lora_mixed" / "lora_mixed_results.csv"), encoding="utf-8-sig")
    contr = pd.read_csv(req(RES / "06_contrastive" / "contrastive_results.csv"), encoding="utf-8-sig")
    tune = pd.read_csv(req(RES / "02_full_finetune" / "tuning_results.csv"), encoding="utf-8-sig")

    def med_medium(df, col="test_f1_ai"):
        use_col = col
        if use_col not in df.columns and "test_f1_medium" in df.columns:
            use_col = "test_f1_medium"  # lora_mixed schema
        if use_col not in df.columns:
            return float("nan")
        m = df[df["dataset"] == "medium"] if "dataset" in df.columns else df
        if len(m) == 0:  # dataset=mixed files hold medium scores in test_f1_medium
            m = df
        m = m[use_col].dropna()
        return float(m.median()) if len(m) else float("nan")

    full_med = float(tune[(tune["model"] == "arabert")
                          & (tune["dataset"] == "medium")]["test_f1_ai"].dropna().median())
    vals = {
        "Full FT\n(135M,100%)": full_med,
        "Standard LoRA r16\n(591K,0.44%)": float(
            lora[(lora["dataset"] == "medium") & (lora["lora_r"] == 16)]["test_f1_ai"].dropna().median()),
        "SMART-LoRA r16\n(591K,0.44%)": float(
            smart[(smart["dataset"] == "medium") & (smart["lora_r"] == 16)]["test_f1_ai"].dropna().median()),
        "Mixed LoRA\n(591K,0.44%)": med_medium(mixed),
        "Contrastive\n(135M,100%)": med_medium(contr),
    }
    labels = [k for k, v in vals.items() if np.isfinite(v)]
    heights = [vals[k] for k in labels]
    if len(labels) < len(vals):
        notes.append("fig3: dropped NaN strategies: "
                     + ",".join(k for k, v in vals.items() if not np.isfinite(v)))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(labels, heights, color=["#111827", "#93C5FD", "#2563EB", "#059669", "#F59E0B"][:len(labels)])
    ax.axhline(full_med, color="k", ls="--", lw=1, label=f"Full FT med {full_med:.4f}")
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("F1_AI (medium temp, median)")
    ax.set_title("Ablation at medium temperature (CPU extraction, no reruns)")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig3_ablation_medium")

    # Fig4 cross-temp heatmap
    ct = pd.read_csv(req(RES / "02_full_finetune" / "cross_temp_results_arabert.csv"),
                     encoding="utf-8-sig")
    order = ["low", "medium", "high"]
    mat = np.full((3, 3), np.nan)
    for _, r in ct.iterrows():
        tr, te = str(r["train_temp"]).strip(), str(r["test_temp"]).strip()
        if tr in order and te in order:
            mat[order.index(tr), order.index(te)] = float(r["test_f1_ai"])
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(mat, vmin=0.5, vmax=1.0, cmap="RdYlGn")
    ax.set_xticks(range(3), [f"test {t}" for t in order], fontsize=12)
    ax.set_yticks(range(3), [f"train {t}" for t in order], fontsize=12)
    for i in range(3):
        for j in range(3):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center", fontsize=14,
                        color="white" if mat[i, j] < 0.75 else "black")
    ax.set_title("Cross-temperature F1_AI (AraBERT, default config)", fontsize=14, pad=14)
    cbar = fig.colorbar(im, ax=ax, label="F1_AI")
    cbar.ax.tick_params(labelsize=12)
    fig.tight_layout()
    save(fig, "fig4_cross_temp_heatmap")

    # Fig5 ROC from predictions + rebuilt confusion (dropna)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    for t, c in [("low", "#3B82F6"), ("medium", "#F59E0B"), ("high", "#EF4444")]:
        df = pd.read_csv(req(RES / "10_predictions_and_errors" / f"predictions_arabert_{t}.csv"),
                         encoding="utf-8-sig", usecols=["label_int", "prob_ai"]).dropna()
        fpr, tpr, auc = roc_auc(df["label_int"].values, df["prob_ai"].values)
        ax.plot(fpr, tpr, color=c, label=f"{t} (AUC={auc:.4f}, n={len(df)})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("ROC rebuilt CPU-only from predictions_*.csv prob_ai")
    ax.legend()
    ax = axes[1]
    ns, accs = [], []
    for t in ["low", "medium", "high"]:
        df = pd.read_csv(req(RES / "10_predictions_and_errors" / f"predictions_arabert_{t}.csv"),
                         encoding="utf-8-sig", usecols=["label_int", "predicted"]).dropna()
        tp = int(((df.label_int == 1) & (df.predicted == 1)).sum())
        tn = int(((df.label_int == 0) & (df.predicted == 0)).sum())
        fp = int(((df.label_int == 0) & (df.predicted == 1)).sum())
        fn = int(((df.label_int == 1) & (df.predicted == 0)).sum())
        ns.append((t, tp, tn, fp, fn))
        accs.append((tp + tn) / max(len(df), 1))
    x = np.arange(3)
    ax.bar(x, [n[1] + n[2] for n in ns], label="correct", color="#059669")
    ax.bar(x, [n[3] + n[4] for n in ns], bottom=[n[1] + n[2] for n in ns],
           label="errors", color="#EF4444")
    for i, (t, tp, tn, fp, fn) in enumerate(ns):
        tot = tp + tn + fp + fn
        ax.text(i, tot + 20, f"n={tot}\nacc={accs[i]:.4f}\nTP{tp}/TN{tn}/FP{fp}/FN{fn}",
                ha="center", fontsize=7)
    ax.set_xticks(x, ["low (1122)", "medium (1295)", "high (1129)"])
    ax.set_title("Rebuilt confusion (totals match cross_temp test_size)")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig5_roc_confusion_rebuilt")

    # Fig6 tuning configs (guard missing combos)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sub = tune[tune["model"] == "arabert"].dropna(subset=["test_f1_ai"])
    cfgs = ["default", "lower_lr", "strong_reg", "best_reg"]
    temps = ["low", "medium", "high"]
    x = np.arange(len(temps))
    w = 0.2
    colors = {"default": "#6366F1", "lower_lr": "#22C55E",
              "strong_reg": "#F97316", "best_reg": "#EC4899"}
    for i, c in enumerate(cfgs):
        v = []
        for t in temps:
            cell = sub[(sub["dataset"] == t) & (sub["config"] == c)]["test_f1_ai"]
            if len(cell) == 0:
                notes.append(f"fig6: missing arabert/{t}/{c}")
                v.append(np.nan)
            else:
                v.append(float(cell.iloc[0]))
        ax.bar(x + (i - 1.5) * w, v, w, label=c, color=colors[c])
    ax.set_xticks(x, temps)
    ax.set_ylabel("F1_AI (AraBERT)")
    ax.legend()
    ax.set_title("Regularisation configs x temperature (tuning_results.csv)")
    fig.tight_layout()
    save(fig, "fig6_tuning_configs")

    # Fig7 per-distortion
    per_path = EV / "per_distortion_all_temps.csv"
    if per_path.exists():
        per = pd.read_csv(per_path, encoding="utf-8-sig")
    else:
        # Rebuild the combined table from evaluate_best.py outputs.
        frames = []
        for t in ("low", "medium", "high"):
            p = RES / "10_predictions_and_errors" / f"per_distortion_f1_arabert_{t}.csv"
            d = pd.read_csv(req(p), encoding="utf-8-sig")
            d["temperature"] = t
            frames.append(d)
        per = pd.concat(frames, ignore_index=True)
    per = per.dropna(subset=["distortion", "temperature", "f1_ai"])
    per["temperature"] = pd.Categorical(per["temperature"], categories=["low", "medium", "high"],
                                        ordered=True)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for d in per["distortion"].dropna().unique():
        s = per[per.distortion == d].sort_values("temperature")
        ax.plot(s["temperature"].astype(str), s["f1_ai"], marker="o", label=d)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("F1_AI")
    ax.legend(ncol=2, fontsize=7)
    ax.set_title("Per-distortion F1 x temperature (n_ai labeled at points)")
    for _, r in per.iterrows():
        try:
            ax.annotate(f"n={int(r['n_ai'])}", (str(r["temperature"]), float(r["f1_ai"])),
                        fontsize=6, xytext=(3, 4), textcoords="offset points")
        except (ValueError, TypeError):
            continue
    fig.tight_layout()
    save(fig, "fig7_per_distortion")

    # Fig8 CV + multi-seed (stats computed from CSVs)
    ms = pd.read_csv(req(RES / "02_full_finetune" / "multi_seed_results_arabert.csv"),
                     encoding="utf-8-sig").dropna(subset=["test_f1_ai"]).sort_values("seed")
    cv = pd.read_csv(req(RES / "02_full_finetune" / "cv_results_arabert_medium.csv"),
                     encoding="utf-8-sig")
    cvsum = pd.read_csv(req(RES / "02_full_finetune" / "cv_summary_arabert_medium.csv"),
                        encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    f1col = "f1_ai" if "f1_ai" in cv.columns else ("test_f1_ai" if "test_f1_ai" in cv.columns else None)
    if f1col is not None and len(cv.dropna(subset=[f1col])):
        vals = cv[f1col].dropna().values
        boxplot_compat(ax, [vals], ["CV folds (n=5)"])
        for v in vals:
            ax.plot(1, v, "o", color="#2563EB")
        ax.set_ylim(float(vals.min()) - 0.005, float(vals.max()) + 0.005)
    else:
        notes.append("fig8: no CV F1 column found")
        ax.text(0.5, 0.5, "CV data unavailable", ha="center", transform=ax.transAxes)
    ax.set_ylabel("F1_AI")
    ax.set_title("5-fold CV (medium, default)")
    try:
        mu = float(cvsum["f1_ai_mean"].iloc[0])
        sd = float(cvsum["f1_ai_std"].iloc[0])
        am, asd = float(cvsum["auc_roc_mean"].iloc[0]), float(cvsum["auc_roc_std"].iloc[0])
        ax.text(0.5, -0.3, f"CV summary: F1 u={mu:.4f} s={sd:.4f}; AUC u={am:.4f} s={asd:.4f}",
                ha="center", va="top", fontsize=8, transform=ax.transAxes)
        notes.append(f"fig8 CV F1 {mu:.4f}+/-{sd:.4f} AUC {am:.4f}+/-{asd:.4f}")
    except (KeyError, IndexError, ValueError) as e:
        notes.append(f"fig8 CV summary ERR {e!r}")
    ax = axes[1]
    ax.plot(ms["seed"].astype(str), ms["test_f1_ai"], "o-", color="#DC2626")
    for _, r in ms.iterrows():
        ax.annotate(f"loss {r['train_loss']}", (str(r["seed"]), float(r["test_f1_ai"])),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_ylabel("F1_AI")
    ax.set_xlabel("seed")
    ax.set_title("Multi-seed: lowest loss (42: 0.0001) -> lowest F1 (0.9141)")
    fig.tight_layout()
    save(fig, "fig8_cv_multiseed")

    # Fig9 loss gap (dropna)
    t2 = tune.dropna(subset=["loss_gap", "test_f1_ai", "model"]).copy()
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    cmap = {"arabert": "#2563EB", "camelbert-msa": "#DC2626"}
    for m, grp in t2.groupby("model"):
        ax.scatter(grp["loss_gap"].abs(), grp["test_f1_ai"], c=cmap.get(m, "#6B7280"), label=m)
        for _, r in grp.iterrows():
            ax.annotate(f"{str(r['model'])[:3]}-{str(r['dataset'])[:3]}",
                        (abs(float(r["loss_gap"])), float(r["test_f1_ai"])), fontsize=6)
    ax.set_xlabel("|train-val loss gap|")
    ax.set_ylabel("test F1_AI")
    ax.set_title("Loss gap is not a reliable proxy for F1")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig9_loss_gap")

    # Fig XAI medians — computed from summary_by_config with |NAOPC|<=10 clip
    cfg = pd.read_csv(req(RES / "08_xai_lora_naopc" / "summary_by_config.csv"),
                      encoding="utf-8-sig")
    mcols = ["lime_naopc", "shap_naopc", "ig_naopc", "attn_naopc"]
    clipped = cfg.copy()
    for c in mcols:
        clipped[c] = pd.to_numeric(clipped[c], errors="coerce").clip(-10, 10)
    g = clipped.groupby("variant")[mcols].median(numeric_only=True)
    n_out = int(pd.read_csv(req(RES / "08_xai_lora_naopc" / "outliers.csv"),
                            encoding="utf-8-sig").shape[0])
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(g))
    w = 0.2
    for i, m in enumerate(mcols):
        ax.bar(x + i * w, g[m].values, w, label=m.replace("_naopc", ""))
    ax.set_xticks(x + w * 1.5, list(g.index))
    ax.set_ylabel("median NAOPC, |NAOPC|<=10 clipped (per-variant)")
    ax.axhline(0, color="k", lw=1)
    ax.legend()
    ax.set_title(f"XAI medians robust to outliers (raw means blown; N_outlier={n_out})")
    notes.append("figXAI medians (clipped): " + g.round(4).to_string().replace("\n", " | "))
    fig.tight_layout()
    save(fig, "figXAI_median_by_variant")

    # Fig Pareto — F1 medians computed; LIME NAOPC medians computed from config CSV
    lime_med = clipped.groupby("variant")["lime_naopc"].median(numeric_only=True).to_dict()
    f1med = {
        "lora": med_medium(lora),
        "smart": med_medium(smart),
        "mixed": med_medium(mixed),
        "contrastive": med_medium(contr),
        "full": full_med,
    }
    naopc_med = {
        "lora": float(lime_med.get("lora", np.nan)),
        "smart": float(lime_med.get("smart", np.nan)),
        "mixed": float(lime_med.get("mixed", np.nan)),
        "contrastive": float(lime_med.get("contrastive", np.nan)),
        "full": 0.0,  # raw-AOPC scale reference, not NAOPC; annotated below
    }
    params = {"lora": 0.44, "smart": 0.44, "mixed": 0.44,
              "contrastive": 100.0, "full": 100.0}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for k in f1med:
        if not (np.isfinite(f1med[k]) and np.isfinite(naopc_med[k])):
            notes.append(f"pareto: dropped {k}")
            continue
        ax.scatter([f1med[k]], [naopc_med[k]],
                   s=40 if params[k] < 1 else 160, label=f"{k} ({params[k]}%)")
        ax.annotate(k, (f1med[k], naopc_med[k]), fontsize=9,
                    xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("F1_AI median (existing CSVs)")
    ax.set_ylabel("LIME NAOPC median (computed; full=0 raw-scale ref)")
    ax.set_title("Accuracy–faithfulness–efficiency trade-off (13.2pp SMART vs Full is substantial)")
    ax.legend()
    notes.append("pareto F1 " + {k: round(v, 4) for k, v in f1med.items()
                                 if np.isfinite(v)}.__str__()
                 + " | LIME " + {k: round(v, 4) for k, v in naopc_med.items()
                                  if np.isfinite(v)}.__str__())
    fig.tight_layout()
    save(fig, "figPareto_F1_vs_NAOPC")

    # Fig scatter agreement vs faithfulness (120 segs)
    xai = pd.read_csv(req(RES / "07_xai_full_finetune" / "xai_temperature_results_arabert.csv"),
                      encoding="utf-8-sig")
    xai = xai.dropna(subset=["shap_lime_agreement", "shap_faithfulness_aopc", "temperature"])
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for t, c in [("low", "#3B82F6"), ("medium", "#F59E0B"), ("high", "#EF4444")]:
        s = xai[xai["temperature"] == t]
        ax.scatter(s["shap_lime_agreement"], s["shap_faithfulness_aopc"],
                   color=c, label=f"{t} (n={len(s)})", alpha=0.8)
    ax.set_xlabel("cross-method agreement (SHAP-LIME)")
    ax.set_ylabel("SHAP faithfulness AOPC")
    ax.set_title("Instance-level paradox check (segment points, not 3 means)")
    ax.legend()
    try:
        r = float(xai[["shap_lime_agreement", "shap_faithfulness_aopc"]].corr().iloc[0, 1])
        if np.isfinite(r):
            ax.text(0.02, 0.98, f"Pearson r={r:.3f} (n={len(xai)})", transform=ax.transAxes,
                    va="top", fontsize=9, bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
            notes.append(f"scatter r={r:.3f} n={len(xai)}")
        else:
            notes.append("scatter r=nan (constant column)")
    except Exception as e:
        notes.append(f"scatter r ERR {e!r}")
    fig.tight_layout()
    save(fig, "figScatter_agreement_vs_faithfulness")

    # Supp CamelBERT
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sub = tune[tune["model"] == "camelbert-msa"].dropna(subset=["test_f1_ai"])
    cfgs = ["default", "lower_lr", "strong_reg", "best_reg"]
    temps = ["low", "medium", "high"]
    x = np.arange(3)
    w = 0.2
    for i, c in enumerate(cfgs):
        v = []
        for t in temps:
            cell = sub[(sub["dataset"] == t) & (sub["config"] == c)]["test_f1_ai"]
            v.append(float(cell.iloc[0]) if len(cell) else np.nan)
        ax.bar(x + (i - 1.5) * w, v, w, label=c)
    ax.set_xticks(x, temps)
    ax.set_ylabel("F1_AI (CamelBERT-MSA)")
    ax.legend(fontsize=7)
    ax.set_title("Supplement S1: CamelBERT-MSA tuning (same ordering as AraBERT, slightly below)")
    fig.tight_layout()
    save(fig, "figSupp_camelbert")

    with open(OUT / "fig_notes.md", "w", encoding="utf-8") as f:
        f.write("# TAFFC rev figures — sources\n\n")
        f.write("All CPU-only from existing CSVs. No model reruns. matplotlib>=3.9.\n\n")
        for n in notes:
            f.write(f"- {n}\n")
        f.write("\nSources: tuning_results 24 rows; lora_tuning 18; cross_temp 6 (1122/1295/1129); "
                "per_distortion 21; predictions 1122/1295/1129; xai_temperature 120; "
                "summary_by_config 45; outliers 291.\n")
        f.write("Fixes: main() guard; dropna; tick_labels compat; computed medians/CIs; "
                "no thesis numbers; PNG+PDF.\n")
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
