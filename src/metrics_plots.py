"""Pérdida híbrida FP32, Overlap-Add, Pearson (5 y 4 dedos), matriz 5x5 de crosstalk y gráficas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .preprocessing_p0 import P0_PARAMS, SUBJECT_SPECS, THESIS_BASELINE_P0_A5


def mse_cosine_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mse_weight: float = 0.5,
    cosine_weight: float = 0.5,
    cosine_eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcula pérdida híbrida estrictamente en FP32: 0.5*MSE + 0.5*(1 - cos)."""
    p = pred.float()
    t = target.float()
    mse = F.mse_loss(p, t)
    cos = F.cosine_similarity(p, t, dim=-1, eps=cosine_eps).mean()
    loss = mse_weight * mse + cosine_weight * (1.0 - cos)
    return loss, mse, cos


def overlap_add(window_preds: np.ndarray, starts: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Reconstruye trayectoria continua desde ventanas solapadas (N, 5, W) sobre [lo, hi)."""
    n_out, width = window_preds.shape[1], window_preds.shape[2]
    total_len = hi - lo
    acc = np.zeros((n_out, total_len), dtype=np.float64)
    count = np.zeros(total_len, dtype=np.float64)
    for pred, start in zip(window_preds, starts):
        a = int(start) - lo
        if a < 0 or a + width > total_len:
            raise ValueError(f"Ventana [{start}, {start + width}) fuera de [{lo}, {hi})")
        acc[:, a:a + width] += pred
        count[a:a + width] += 1.0
    if np.any(count == 0):
        raise ValueError("Existen instantes sin cobertura en Overlap-Add")
    return acc / count


def pearson_per_channel(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    r = np.full(y_true.shape[0], np.nan, dtype=np.float64)
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(p))):
            continue
        if np.std(t) <= eps * max(1.0, float(np.max(np.abs(t)))) or np.std(p) <= eps * max(1.0, float(np.max(np.abs(p)))):
            continue
        r[i] = float(np.corrcoef(t, p)[0, 1])
    return r


def concordance_ccc(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    mt, mp = float(np.mean(y_true)), float(np.mean(y_pred))
    vt, vp = float(np.var(y_true)), float(np.var(y_pred))
    cov = float(np.mean((y_true - mt) * (y_pred - mp)))
    denom = vt + vp + (mt - mp) ** 2
    return float((2.0 * cov) / denom) if denom > eps else 0.0


def compute_trajectory_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    fingers = P0_PARAMS["fingers"]
    bci4_set = P0_PARAMS["bci4_official_fingers"]
    r = pearson_per_channel(y_true, y_pred)
    valid = bool(np.all(np.isfinite(r)))

    out: dict[str, Any] = {
        "valid": valid,
        "pearson": {f: (float(v) if np.isfinite(v) else None) for f, v in zip(fingers, r)},
        "ccc": {},
        "mse": {},
        "rmse": {},
    }
    for f, t, p in zip(fingers, y_true, y_pred):
        finite = bool(np.all(np.isfinite(p)) and np.all(np.isfinite(t)))
        mse_val = float(np.mean((t - p) ** 2)) if finite else np.nan
        out["mse"][f] = float(mse_val) if np.isfinite(mse_val) else None
        out["rmse"][f] = float(np.sqrt(mse_val)) if np.isfinite(mse_val) else None
        out["ccc"][f] = concordance_ccc(t, p) if finite else None

    out["pearson_macro"] = float(np.mean(r)) if valid else None
    bci4_vals = [out["pearson"][f] for f in bci4_set]
    out["pearson_bci4_4fingers"] = float(np.mean(bci4_vals)) if all(v is not None for v in bci4_vals) else None
    for name in ("ccc", "mse", "rmse"):
        vals = [out[name][f] for f in fingers]
        out[f"{name}_macro"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    return out


def compute_5x5_finger_correlation_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Matriz 5x5 de correlación de Pearson entre los 5 dedos reales (filas) y predichos (cols)."""
    mat = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            t, p = y_true[i], y_pred[j]
            if np.std(t) <= 1e-12 or np.std(p) <= 1e-12:
                mat[i, j] = np.nan
            else:
                mat[i, j] = float(np.corrcoef(t, p)[0, 1])
    return mat


def save_and_plot_5x5_crosstalk(
    matrix_5x5: np.ndarray, subject: str, out_dir: str | Path, tag: str = "mean_3seeds",
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = P0_PARAMS["fingers_es"]
    df = pd.DataFrame(matrix_5x5, index=[f"Real_{n}" for n in names], columns=[f"Pred_{n}" for n in names])
    csv_path = out / f"{subject}_finger_corr_matrix_{tag}.csv"
    df.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    im = ax.imshow(matrix_5x5, vmin=-0.2, vmax=1.0, cmap="RdYlBu_r")
    ax.set_xticks(np.arange(5))
    ax.set_yticks(np.arange(5))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Dedo Predicho")
    ax.set_ylabel("Dedo Real")
    ax.set_title(f"Matriz de Correlación Cruzada 5×5 — {subject} ({tag})", fontweight="bold")
    for i in range(5):
        for j in range(5):
            val = matrix_5x5[i, j]
            color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    fig.tight_layout()
    png_path = out / f"{subject}_finger_corr_matrix_{tag}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return csv_path, png_path


def plot_cv_curves(history_df: pd.DataFrame, subject: str, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folds = sorted(history_df["fold"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
    for fold in folds:
        sub = history_df[history_df["fold"] == fold]
        axes[0].plot(sub["epoch"], sub["val_loss"], label=f"{fold} val")
        axes[1].plot(sub["epoch"], sub["val_pearson"], label=f"{fold} val")
        axes[2].plot(sub["epoch"], sub["val_ccc"], label=f"{fold} val")
    axes[0].set_title("Pérdida de Validación (CV)")
    axes[1].set_title("Pearson Macro de Validación (CV)")
    axes[2].set_title("CCC Macro de Validación (CV)")
    for ax in axes:
        ax.set_xlabel("Época")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Curvas de Validación Cruzada B1–B5 (P0 + A5-PixelShuffle) — {subject}", fontweight="bold")
    fig.tight_layout()
    png_path = out / f"{subject}_cv_curves.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png_path


def plot_test_trajectories(
    y_true: np.ndarray, y_pred: np.ndarray, subject: str, out_dir: str | Path,
    seconds_to_show: float = 40.0, fs_features: int = 100,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_cols = min(int(seconds_to_show * fs_features), y_true.shape[1])
    t_sec = np.arange(n_cols) / fs_features
    names = P0_PARAMS["fingers_es"]

    fig, axes = plt.subplots(5, 1, figsize=(13, 10), dpi=300, sharex=True)
    for idx, (ax, fname) in enumerate(zip(axes, names)):
        r = float(np.corrcoef(y_true[idx], y_pred[idx])[0, 1])
        ax.plot(t_sec, y_true[idx, :n_cols], label="Real (test_dg)", color="#222222", linewidth=1.1)
        ax.plot(t_sec, y_pred[idx, :n_cols], label=f"Predicción Overlap-Add (r={r:.3f})", color="#1f77b4", linewidth=1.0, alpha=0.9)
        ax.set_ylabel(fname)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Tiempo en Test oficial (s)")
    fig.suptitle(f"Trayectorias Reales vs. Predichas (P0 + A5-PixelShuffle) — {subject}", fontweight="bold")
    fig.tight_layout()
    png_path = out / f"{subject}_test_trajectories.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png_path


def consolidate_global_results(results_dir: str | Path) -> dict[str, Path]:
    """Consolida S1-S3 en matriz global 3x5 y tabla final vs. Tesis P0+A5 y DTCNet."""
    res_dir = Path(results_dir)
    summaries = []
    finger_matrix = np.zeros((3, 5), dtype=np.float64)
    subjects = ["S1", "S2", "S3"]
    fingers = P0_PARAMS["fingers"]

    for i, subj in enumerate(subjects):
        s_path = res_dir / f"{subj}_test_summary.json"
        if not s_path.exists():
            raise FileNotFoundError(f"Falta resumen de {subj} en {s_path}")
        data = json.loads(s_path.read_text(encoding="utf-8"))
        summaries.append(data)
        for j, f in enumerate(fingers):
            finger_matrix[i, j] = data["mean_pearson_per_finger"][f]

    # Matriz global 3x5 (Sujeto x Dedo)
    df_3x5 = pd.DataFrame(finger_matrix, index=subjects, columns=P0_PARAMS["fingers_es"])
    df_3x5["Pearson_5_Macro"] = [s["test_pearson_5_mean"] for s in summaries]
    df_3x5["Pearson_BCI4_4_Macro"] = [s["test_pearson_bci4_mean"] for s in summaries]
    df_3x5["Tesis_P0_A5"] = [THESIS_BASELINE_P0_A5[s] for s in subjects]
    df_3x5["Delta_vs_Tesis"] = df_3x5["Pearson_5_Macro"] - df_3x5["Tesis_P0_A5"]
    p_3x5_csv = res_dir / "global_3x5_subject_finger_matrix.csv"
    df_3x5.to_csv(p_3x5_csv)

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=300)
    im = ax.imshow(finger_matrix, vmin=0.2, vmax=0.95, cmap="viridis")
    ax.set_xticks(np.arange(5))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(P0_PARAMS["fingers_es"])
    ax.set_yticklabels(subjects)
    ax.set_title("Matriz Global 3×5: Pearson por Sujeto y Dedo (P0 + A5-PixelShuffle)", fontweight="bold")
    for i in range(3):
        for j in range(5):
            val = finger_matrix[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color="white" if val < 0.65 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Pearson r")
    fig.tight_layout()
    p_3x5_png = res_dir / "global_3x5_subject_finger_matrix.png"
    fig.savefig(p_3x5_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Tabla comparativa final
    g_r5 = float(np.mean([s["test_pearson_5_mean"] for s in summaries]))
    g_r4 = float(np.mean([s["test_pearson_bci4_mean"] for s in summaries]))
    g_ccc = float(np.mean([s["test_ccc_mean"] for s in summaries]))
    g_mse = float(np.mean([s["test_mse_mean"] for s in summaries]))

    comp_df = pd.DataFrame([
        {
            "model": "P0 + A5 (Tesis b1b5_fixed)",
            "S1_r": THESIS_BASELINE_P0_A5["S1"],
            "S2_r": THESIS_BASELINE_P0_A5["S2"],
            "S3_r": THESIS_BASELINE_P0_A5["S3"],
            "global_pearson_5": THESIS_BASELINE_P0_A5["pearson_macro"],
            "global_pearson_bci4": None,
            "global_ccc": THESIS_BASELINE_P0_A5["ccc_macro"],
            "global_mse": THESIS_BASELINE_P0_A5["mse_macro"],
            "delta_r_vs_tesis": 0.0,
        },
        {
            "model": "P0 + A5-PixelShuffle (ICNR 1D)",
            "S1_r": summaries[0]["test_pearson_5_mean"],
            "S2_r": summaries[1]["test_pearson_5_mean"],
            "S3_r": summaries[2]["test_pearson_5_mean"],
            "global_pearson_5": g_r5,
            "global_pearson_bci4": g_r4,
            "global_ccc": g_ccc,
            "global_mse": g_mse,
            "delta_r_vs_tesis": g_r5 - THESIS_BASELINE_P0_A5["pearson_macro"],
        },
        {
            "model": "DTCNet (Referencia bibliográfica)",
            "S1_r": None, "S2_r": None, "S3_r": None,
            "global_pearson_5": None, "global_pearson_bci4": None,
            "global_ccc": None, "global_mse": None, "delta_r_vs_tesis": None,
        },
    ])
    p_comp_csv = res_dir / "global_comparison_vs_thesis.csv"
    comp_df.to_csv(p_comp_csv, index=False)
    return {"global_3x5_csv": p_3x5_csv, "global_3x5_png": p_3x5_png, "global_comparison_csv": p_comp_csv}
