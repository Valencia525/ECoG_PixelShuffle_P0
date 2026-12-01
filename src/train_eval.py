"""Entrenamiento optimizado para A100 (BF16/TF32 + DataLoader pin_memory) y protocolo fiel de 1 fase."""

from __future__ import annotations

import copy
import inspect
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .metrics_plots import (
    compute_5x5_finger_correlation_matrix,
    compute_trajectory_metrics,
    mse_cosine_loss,
    overlap_add,
    plot_cv_curves,
    plot_test_trajectories,
    save_and_plot_5x5_crosstalk,
)
from .model_pixelshuffle import (
    A5PixelShuffleAblationNet,
    benchmark_inference_latency_ms,
    build_a5_pixelshuffle_for_subject,
    count_parameters,
)
from .preprocessing_p0 import (
    P0_PARAMS,
    P0FoldData,
    SUBJECT_SPECS,
    build_filter_bank_p0,
    get_or_compute_p0_fold,
    load_test_subject,
    prepare_p0_test_segment,
    resolve_data_dirs,
    resolve_device,
    resolve_paths,
    seed_for,
)


def set_deterministic(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def verify_a100_runtime(
    device: torch.device,
    use_tf32: bool = True,
    use_bf16: bool = True,
    deterministic: bool = True,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": str(device),
        "gpu_name": "cpu",
        "vram_gb": 0.0,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "tf32": False,
        "amp_dtype": None,
        "deterministic": deterministic,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        gpu_name = torch.cuda.get_device_name(0)
        torch.backends.cuda.matmul.allow_tf32 = bool(use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(use_tf32)
        info["gpu_name"] = gpu_name
        info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        info["tf32"] = bool(use_tf32)
        if use_bf16 and props.major >= 8 and torch.cuda.is_bf16_supported():
            info["amp_dtype"] = torch.bfloat16
        elif use_bf16 and props.major >= 7:
            info["amp_dtype"] = torch.float16
    return info


class WindowDataset(Dataset):
    """Dataset en RAM (pin_memory friendly) sobre los bloques preprocesados de P0."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, train_index: np.ndarray, window: int = 256):
        self.X = torch.from_numpy(X)          # (5, C, T) float32 en RAM
        self.Y = torch.from_numpy(Y)          # (5, 5, T) float32 en RAM
        self.train_index = train_index
        self.window = window

    def __len__(self) -> int:
        return len(self.train_index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        blk, st = int(self.train_index[idx, 0]), int(self.train_index[idx, 1])
        return self.X[blk, :, st:st + self.window], self.Y[blk, :, st:st + self.window]


def _make_train_loader(fold_data: P0FoldData, device: torch.device, seed: int) -> DataLoader:
    ds = WindowDataset(fold_data.X, fold_data.Y, fold_data.train_index, fold_data.window)
    num_workers = 4 if (os.name != "nt" and device.type == "cuda") else 0
    gen = torch.Generator().manual_seed(seed)
    kwargs: dict[str, Any] = {
        "batch_size": P0_PARAMS["batch_size"],
        "shuffle": True,
        "drop_last": True,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "generator": gen,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(ds, **kwargs)


def _apply_light_train_augment(xb: torch.Tensor) -> torch.Tensor:
    """Aumento ligero solo en Train bajo bandera ENABLE_ANTI_OVERFIT: ruido + masking temporal."""
    xb = xb + 0.02 * torch.randn_like(xb)
    b, _, t = xb.shape
    n_blocks = random.randint(1, 2)
    for _ in range(n_blocks):
        st = random.randint(0, max(0, t - 8))
        xb[:, :, st:st + 8] = 0.0
    return xb


class ModelEMA:
    """Exponential Moving Average (decay=0.995) bajo bandera ENABLE_ANTI_OVERFIT."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def apply_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow)


@dataclass
class DecoupledEarlyStopping:
    """Early Stopping desacoplado: nunca sobrescribe un checkpoint con menor val_pearson."""
    patience: int = 10
    min_epochs: int = 15
    max_epochs: int = 50
    min_delta: float = 0.0
    best_score: float = -float("inf")
    best_epoch: int = 0
    wait: int = 0
    best_state: dict[str, torch.Tensor] | None = None

    def update(self, epoch: int, score: float, model: nn.Module) -> tuple[bool, bool]:
        if not np.isfinite(score):
            raise ValueError(f"val_pearson no finito en época {epoch}")
        improved = score > (self.best_score + self.min_delta)
        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.wait = 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return True, False
        if epoch > self.min_epochs:
            self.wait += 1
        stop = (epoch > self.min_epochs) and (self.wait >= self.patience)
        return False, stop

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def make_coupled_adam(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Adam:
    """Adam con L2 acoplada idéntico a TPE_ECoG (decoupled_weight_decay=False)."""
    kwargs: dict[str, Any] = dict(lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)
    if "decoupled_weight_decay" in inspect.signature(torch.optim.Adam.__init__).parameters:
        kwargs["decoupled_weight_decay"] = False
    return torch.optim.Adam(model.parameters(), **kwargs)


@torch.no_grad()
def predict_windows(
    model: nn.Module, X_block: torch.Tensor, starts: np.ndarray,
    window: int = 256, batch_size: int = 128, amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    model.eval()
    preds = []
    offsets = torch.arange(window, device=X_block.device)
    for pos in range(0, len(starts), batch_size):
        st_chunk = torch.as_tensor(starts[pos:pos + batch_size], dtype=torch.long, device=X_block.device)
        xb = X_block[:, st_chunk[:, None] + offsets[None, :]].permute(1, 0, 2)
        with torch.amp.autocast(device_type=X_block.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            yb = model(xb)
        preds.append(yb.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module, fold_data: P0FoldData, X_val_gpu: torch.Tensor,
    amp_dtype: torch.dtype | None = None,
) -> tuple[float, dict[str, Any], np.ndarray]:
    assert fold_data.val_block is not None and fold_data.val_starts is not None
    starts = fold_data.val_starts
    win_preds = predict_windows(model, X_val_gpu, starts, fold_data.window, P0_PARAMS["batch_size"], amp_dtype)

    y_win_true = np.stack([fold_data.Y[fold_data.val_block, :, s:s + fold_data.window] for s in starts], axis=0)
    val_loss = float(mse_cosine_loss(
        torch.from_numpy(win_preds), torch.from_numpy(y_win_true),
        P0_PARAMS["loss_mse_weight"], P0_PARAMS["loss_cosine_weight"], P0_PARAMS["loss_cosine_eps"],
    )[0].item())

    y_pred_orig = fold_data.inverse_y(overlap_add(win_preds, starts, fold_data.valid_lo, fold_data.valid_hi))
    y_true_orig = fold_data.inverse_y(fold_data.Y[fold_data.val_block, :, fold_data.val_target_slice()])
    return val_loss, compute_trajectory_metrics(y_true_orig, y_pred_orig), y_pred_orig


def _train_one_epoch(
    model: nn.Module, optimizer: torch.optim.Optimizer, loader: DataLoader,
    fold_data: P0FoldData, device: torch.device, amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler, enable_anti_overfit: bool, ema: ModelEMA | None,
) -> tuple[float, dict[str, float]]:
    model.train()
    total_loss, n_batches = 0.0, 0
    y_min_t = torch.as_tensor(fold_data.y_min, dtype=torch.float64, device=device)[:, None]
    y_scale_t = torch.as_tensor(fold_data.y_scale, dtype=torch.float64, device=device)[:, None]
    sum_p = torch.zeros(5, dtype=torch.float64, device=device)
    sum_t = torch.zeros(5, dtype=torch.float64, device=device)
    sum_pp = torch.zeros(5, dtype=torch.float64, device=device)
    sum_tt = torch.zeros(5, dtype=torch.float64, device=device)
    sum_tp = torch.zeros(5, dtype=torch.float64, device=device)
    sum_sq = torch.zeros(5, dtype=torch.float64, device=device)
    n_elems = 0

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        if enable_anti_overfit:
            xb = _apply_light_train_augment(xb)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            pred = model(xb)
        # Pérdida híbrida estrictamente en FP32
        loss, _, _ = mse_cosine_loss(pred, yb, P0_PARAMS["loss_mse_weight"], P0_PARAMS["loss_cosine_weight"], P0_PARAMS["loss_cosine_eps"])

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        total_loss += float(loss.item())
        n_batches += 1

        with torch.no_grad():
            p_orig = (pred.detach().to(torch.float64).permute(1, 0, 2).reshape(5, -1) - y_min_t) / y_scale_t
            t_orig = (yb.detach().to(torch.float64).permute(1, 0, 2).reshape(5, -1) - y_min_t) / y_scale_t
            sum_p += p_orig.sum(dim=1)
            sum_t += t_orig.sum(dim=1)
            sum_pp += (p_orig * p_orig).sum(dim=1)
            sum_tt += (t_orig * t_orig).sum(dim=1)
            sum_tp += (t_orig * p_orig).sum(dim=1)
            diff = t_orig - p_orig
            sum_sq += (diff * diff).sum(dim=1)
            n_elems += p_orig.shape[1]

    n_f = float(max(1, n_elems))
    mp, mt = sum_p / n_f, sum_t / n_f
    vp = torch.clamp(sum_pp / n_f - mp * mp, min=1e-15)
    vt = torch.clamp(sum_tt / n_f - mt * mt, min=1e-15)
    cov = sum_tp / n_f - mt * mp
    pearson_ch = cov / torch.sqrt(vt * vp)
    ccc_ch = (2.0 * cov) / torch.clamp(vt + vp + (mt - mp) ** 2, min=1e-15)
    mse_ch = sum_sq / n_f
    return total_loss / max(1, n_batches), {
        "pearson_macro": float(pearson_ch.mean().item()),
        "ccc_macro": float(ccc_ch.mean().item()),
        "mse_macro": float(mse_ch.mean().item()),
    }


def train_cv_fold_1phase(
    fold_data: P0FoldData,
    seed: int,
    device: torch.device,
    use_tf32: bool = True,
    use_bf16: bool = True,
    enable_anti_overfit: bool = False,
    use_torch_compile: bool = False,
) -> dict[str, Any]:
    """Protocolo fiel de 1 sola fase (sin Fase 2) con Early Stopping E_min=15, patience=10, E_max=50."""
    set_deterministic(seed, True)
    rt = verify_a100_runtime(device, use_tf32=use_tf32, use_bf16=use_bf16, deterministic=True)
    amp_dtype = rt["amp_dtype"]
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

    spec = SUBJECT_SPECS[fold_data.subject]
    model: nn.Module = build_a5_pixelshuffle_for_subject(fold_data.subject).to(device)
    if use_torch_compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    optimizer = make_coupled_adam(model, lr=spec["lr"], weight_decay=spec["weight_decay"])
    es_cfg = P0_PARAMS["early_stopping"]
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=es_cfg["max_epochs"], eta_min=spec["lr"] * 0.1)
        if enable_anti_overfit else None
    )
    ema = ModelEMA(model, decay=0.995) if enable_anti_overfit else None

    loader = _make_train_loader(fold_data, device, seed)
    assert fold_data.val_block is not None
    X_val_gpu = torch.as_tensor(fold_data.X[fold_data.val_block], dtype=torch.float32, device=device)

    es = DecoupledEarlyStopping(
        patience=es_cfg["patience"], min_epochs=es_cfg["min_epochs"],
        max_epochs=es_cfg["max_epochs"], min_delta=es_cfg["min_delta"],
    )
    history: list[dict[str, Any]] = []
    prev_val_mse: float | None = None
    prev_val_ccc: float | None = None
    stop_reason = "max_epochs"

    for ep in range(1, es.max_epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_m = _train_one_epoch(model, optimizer, loader, fold_data, device, amp_dtype, scaler, enable_anti_overfit, ema)
        if scheduler is not None:
            scheduler.step()

        eval_model = copy.deepcopy(model) if ema is not None else model
        if ema is not None:
            ema.apply_to(eval_model)
        val_loss, val_m, _ = evaluate_validation(eval_model, fold_data, X_val_gpu, amp_dtype)
        dt = time.perf_counter() - t0

        val_r = float(val_m["pearson_macro"] or 0.0)
        val_ccc = float(val_m["ccc_macro"] or 0.0)
        val_mse = float(val_m["mse_macro"] or 0.0)
        mse_rose = (prev_val_mse is not None) and (val_mse > prev_val_mse)
        ccc_dropped = (prev_val_ccc is not None) and (val_ccc < prev_val_ccc)
        prev_val_mse, prev_val_ccc = val_mse, val_ccc

        is_best, should_stop = es.update(ep, val_r, eval_model)
        history.append({
            "subject": fold_data.subject, "fold": fold_data.fold, "seed": seed, "epoch": ep,
            "train_loss": tr_loss, "val_loss": val_loss,
            "train_pearson": tr_m["pearson_macro"], "val_pearson": val_r,
            "train_ccc": tr_m["ccc_macro"], "val_ccc": val_ccc,
            "train_mse": tr_m["mse_macro"], "val_mse": val_mse,
            "train_val_gap": tr_m["pearson_macro"] - val_r,
            "overtraining_alert": bool(mse_rose or ccc_dropped),
            "is_best": is_best, "epoch_seconds": dt,
        })
        if ep == 1 or ep % 5 == 0 or is_best or should_stop:
            print(f"[{fold_data.subject} {fold_data.fold}] ep {ep}/{es.max_epochs} | tr_loss={tr_loss:.4f} | val_r={val_r:.4f} (best={es.best_score:.4f}) | {dt:.1f}s", flush=True)
        if should_stop:
            stop_reason = "patience_exhausted"
            break

    es.restore(model)
    _, final_val_m, _ = evaluate_validation(model, fold_data, X_val_gpu, amp_dtype)
    return {
        "model": model, "history": history,
        "best_epoch": es.best_epoch, "best_val_pearson": es.best_score,
        "stop_reason": stop_reason, "final_val_metrics": final_val_m, "runtime_info": rt,
    }


def train_fixed_full_1phase(
    fold_data: P0FoldData, n_epochs: int, seed: int, device: torch.device,
    use_tf32: bool = True, use_bf16: bool = True, enable_anti_overfit: bool = False,
) -> dict[str, Any]:
    set_deterministic(seed, True)
    rt = verify_a100_runtime(device, use_tf32=use_tf32, use_bf16=use_bf16, deterministic=True)
    amp_dtype = rt["amp_dtype"]
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

    spec = SUBJECT_SPECS[fold_data.subject]
    model = build_a5_pixelshuffle_for_subject(fold_data.subject).to(device)
    optimizer = make_coupled_adam(model, lr=spec["lr"], weight_decay=spec["weight_decay"])
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=spec["lr"] * 0.1)
        if enable_anti_overfit else None
    )
    ema = ModelEMA(model, decay=0.995) if enable_anti_overfit else None
    loader = _make_train_loader(fold_data, device, seed)

    for ep in range(1, n_epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_m = _train_one_epoch(model, optimizer, loader, fold_data, device, amp_dtype, scaler, enable_anti_overfit, ema)
        if scheduler is not None:
            scheduler.step()
        dt = time.perf_counter() - t0
        if ep == 1 or ep % 5 == 0 or ep == n_epochs:
            print(f"[{fold_data.subject} FULL s{seed}] ep {ep}/{n_epochs} | tr_loss={tr_loss:.4f} | tr_r={tr_m['pearson_macro']:.4f} | {dt:.1f}s", flush=True)

    if ema is not None:
        ema.apply_to(model)
    return {"model": model, "runtime_info": rt}


def run_subject_ablation_pipeline(
    subject: str,
    drive_root: str | Path | None = None,
    use_tf32: bool = True,
    use_bf16: bool = True,
    enable_anti_overfit: bool = False,
) -> dict[str, Any]:
    """Flujo completo autónomo por sujeto: Paso 1 CV (3042) -> Paso 2 Test (3042,4042,5042) -> Paso 3 Reportes."""
    paths = resolve_paths(drive_root)
    comp_dir, labels_dir = resolve_data_dirs()
    device = resolve_device("auto")
    bank = build_filter_bank_p0()
    res_dir, ckpt_dir, cache_dir = paths["resultados"], paths["checkpoints"], paths["cache_p0"]
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Paso X.1: CV B1-B5 con semilla base 3042
    cv_summary_path = res_dir / f"cv_summary_{subject}.json"
    cv_hist_path = res_dir / f"cv_epoch_history_{subject}.csv"
    if cv_summary_path.exists() and cv_hist_path.exists():
        cv_summary = json.loads(cv_summary_path.read_text(encoding="utf-8"))
        cv_hist_df = pd.read_csv(cv_hist_path)
    else:
        fold_rows, hist_rows, best_epochs = [], [], []
        for fold_name in P0_PARAMS["block_names"]:
            fd = get_or_compute_p0_fold(subject, fold_name, cache_dir, comp_dir, bank=bank, device=device)
            seed = seed_for(subject, fold_name, P0_PARAMS["cv_seed_base"])
            cv_res = train_cv_fold_1phase(fd, seed, device, use_tf32=use_tf32, use_bf16=use_bf16, enable_anti_overfit=enable_anti_overfit)
            best_epochs.append(cv_res["best_epoch"])
            hist_rows.extend(cv_res["history"])
            fm = cv_res["final_val_metrics"]
            fold_rows.append({
                "fold": fold_name, "seed": seed, "best_epoch": cv_res["best_epoch"],
                "val_pearson_5": fm["pearson_macro"], "val_ccc": fm["ccc_macro"], "val_mse": fm["mse_macro"],
            })
        cv_hist_df = pd.DataFrame(hist_rows)
        cv_hist_df.to_csv(cv_hist_path, index=False)
        cv_summary = {
            "subject": subject,
            "median_epochs": int(np.median(best_epochs)),
            "cv_mean_pearson_5": float(np.mean([r["val_pearson_5"] for r in fold_rows])),
            "cv_mean_ccc": float(np.mean([r["val_ccc"] for r in fold_rows])),
            "cv_mean_mse": float(np.mean([r["val_mse"] for r in fold_rows])),
            "folds": fold_rows,
        }
        cv_summary_path.write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")

    plot_cv_curves(cv_hist_df, subject, res_dir)
    median_epochs = int(cv_summary["median_epochs"])

    # Paso X.2: Test Hold-Out b1b5_fixed (semillas 3042, 4042, 5042)
    full_fd = get_or_compute_p0_fold(subject, None, cache_dir, comp_dir, bank=bank, device=device)
    test_raw = load_test_subject(comp_dir, labels_dir, subject)
    test_seg = prepare_p0_test_segment(test_raw["ecog"], test_raw["glove"], full_fd, bank=bank, device=device)
    X_test_gpu = torch.as_tensor(test_seg.X, dtype=torch.float32, device=device)
    amp_dtype = verify_a100_runtime(device, use_tf32=use_tf32, use_bf16=use_bf16)["amp_dtype"]

    seed_results, pruning_rows, preds_by_seed, matrices_5x5 = [], [], [], []
    for base in P0_PARAMS["test_seed_bases"]:
        seed = seed_for(subject, 4, base)
        tr_full = train_fixed_full_1phase(full_fd, median_epochs, seed, device, use_tf32=use_tf32, use_bf16=use_bf16, enable_anti_overfit=enable_anti_overfit)
        model = tr_full["model"]
        win_preds = predict_windows(model, X_test_gpu, test_seg.starts, full_fd.window, P0_PARAMS["batch_size"], amp_dtype)
        y_pred_orig = full_fd.inverse_y(overlap_add(win_preds, test_seg.starts, test_seg.lo, test_seg.hi))
        m = compute_trajectory_metrics(test_seg.y_true, y_pred_orig)
        mat_5x5 = compute_5x5_finger_correlation_matrix(test_seg.y_true, y_pred_orig)
        save_and_plot_5x5_crosstalk(mat_5x5, subject, res_dir, tag=f"seed_{base}")

        seed_ckpt_dir = ckpt_dir / subject / f"seed_{base}"
        seed_ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = seed_ckpt_dir / "model.pt"
        torch.save({"state_dict": model.state_dict(), "subject": subject, "seed": seed, "test_metrics": m}, ckpt_path)
        size_mb = ckpt_path.stat().st_size / (1024.0 ** 2)
        n_params = count_parameters(model)
        lat = benchmark_inference_latency_ms(model, full_fd.n_channels * full_fd.n_freqs, device=device, use_bf16=use_bf16)

        preds_by_seed.append(y_pred_orig)
        matrices_5x5.append(mat_5x5)
        seed_results.append({"seed_base": base, "seed": seed, "metrics": m, **lat})
        pruning_rows.append({
            "subject": subject, "seed_base": base, "n_parameters": n_params,
            "size_mb": round(size_mb, 3), **lat,
            "test_pearson_5": m["pearson_macro"], "test_pearson_bci4": m["pearson_bci4_4fingers"],
            "test_ccc": m["ccc_macro"], "test_mse": m["mse_macro"],
        })

    (res_dir / f"{subject}_pruning_registry.json").write_text(json.dumps(pruning_rows, indent=2), encoding="utf-8")

    # Paso X.3: Matriz 5x5 promedio de 3 semillas, tabla por dedo y brecha CV -> Test
    mean_5x5 = np.mean(matrices_5x5, axis=0)
    save_and_plot_5x5_crosstalk(mean_5x5, subject, res_dir, tag="mean_3seeds")
    mean_pred = np.mean(preds_by_seed, axis=0)
    plot_test_trajectories(test_seg.y_true, mean_pred, subject, res_dir)

    fingers = P0_PARAMS["fingers"]
    mean_r_finger = {f: float(np.mean([s["metrics"]["pearson"][f] for s in seed_results])) for f in fingers}
    mean_ccc_finger = {f: float(np.mean([s["metrics"]["ccc"][f] for s in seed_results])) for f in fingers}
    mean_mse_finger = {f: float(np.mean([s["metrics"]["mse"][f] for s in seed_results])) for f in fingers}
    pd.DataFrame([
        {
            "subject": subject, "finger": f, "finger_es": f_es,
            "pearson_mean": mean_r_finger[f], "ccc_mean": mean_ccc_finger[f], "mse_mean": mean_mse_finger[f],
        }
        for f, f_es in zip(fingers, P0_PARAMS["fingers_es"])
    ]).to_csv(res_dir / f"{subject}_per_finger_metrics.csv", index=False)

    test_r5 = float(np.mean([s["metrics"]["pearson_macro"] for s in seed_results]))
    test_r4 = float(np.mean([s["metrics"]["pearson_bci4_4fingers"] for s in seed_results]))
    test_ccc = float(np.mean([s["metrics"]["ccc_macro"] for s in seed_results]))
    test_mse = float(np.mean([s["metrics"]["mse_macro"] for s in seed_results]))

    summary_out = {
        "subject": subject,
        "median_epochs": median_epochs,
        "thesis_test_pearson": SUBJECT_SPECS[subject]["thesis_test_pearson"],
        "test_pearson_5_mean": test_r5,
        "test_pearson_bci4_mean": test_r4,
        "test_ccc_mean": test_ccc,
        "test_mse_mean": test_mse,
        "delta_vs_thesis": test_r5 - SUBJECT_SPECS[subject]["thesis_test_pearson"],
        "cv_to_test_gap": {
            "delta_pearson": test_r5 - cv_summary["cv_mean_pearson_5"],
            "delta_ccc": test_ccc - cv_summary["cv_mean_ccc"],
            "delta_mse": test_mse - cv_summary["cv_mean_mse"],
        },
        "mean_pearson_per_finger": mean_r_finger,
        "seeds": seed_results,
    }
    (res_dir / f"{subject}_test_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    return summary_out
