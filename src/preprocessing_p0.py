"""Preprocesamiento P0 exacto de TPE_ECoG (con CMR espacial, sin fuga temporal) y caché rápida en SSD local."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import mne
import numpy as np
import torch
from scipy import signal
from scipy.fft import next_fast_len
from scipy.interpolate import CubicSpline
from scipy.io import loadmat
from sklearn.preprocessing import MinMaxScaler, RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVE_ROOT = Path("/content/drive/MyDrive/ECoG_PixelShuffle_P0")

# Configuración exacta de referencia extraída en modo solo lectura de ./TPE_ECoG/configs/tpe.yaml y ./TPE_ECoG/src/ecog_tpe/space.py
SUBJECT_SPECS: dict[str, dict[str, Any]] = {
    "S1": {
        "file_index": 1,
        "n_channels_raw": 62,
        "excluded": [54],
        "n_channels_used": 61,
        "kernel_size": 5,
        "encoder_levels": 5,
        "base_filters": 64,
        "lr": 1.38e-4,
        "weight_decay": 2.60e-7,
        "thesis_test_pearson": 0.6723,
    },
    "S2": {
        "file_index": 2,
        "n_channels_raw": 48,
        "excluded": [20, 37],
        "n_channels_used": 46,
        "kernel_size": 7,
        "encoder_levels": 5,
        "base_filters": 96,
        "lr": 5.16e-5,
        "weight_decay": 9.43e-7,
        "thesis_test_pearson": 0.5490,
    },
    "S3": {
        "file_index": 3,
        "n_channels_raw": 64,
        "excluded": [49],
        "n_channels_used": 63,
        "kernel_size": 7,
        "encoder_levels": 5,
        "base_filters": 64,
        "lr": 5.10e-5,
        "weight_decay": 2.39e-6,
        "thesis_test_pearson": 0.7796,
    },
}

THESIS_BASELINE_P0_A5: dict[str, Any] = {
    "label": "P0 + A5 (Tesis b1b5_fixed)",
    "S1": 0.6723,
    "S2": 0.5490,
    "S3": 0.7796,
    "pearson_macro": 0.6669,
    "ccc_macro": 0.5759,
    "mse_macro": 0.6257,
}

P0_PARAMS: dict[str, Any] = {
    "fs_ecog": 1000,
    "fs_features": 100,
    "decim": 10,
    "n_samples_dev": 400000,
    "n_samples_test": 200000,
    "n_blocks": 5,
    "block_names": ["B1", "B2", "B3", "B4", "B5"],
    "block_columns": 8000,
    "glove_hold_rows": 40,
    "fingers": ["thumb", "index", "middle", "ring", "little"],
    "fingers_es": ["Pulgar", "Índice", "Medio", "Anular", "Meñique"],
    "bci4_official_fingers": ["thumb", "index", "middle", "little"],
    "clip_k": 25.0,
    "mad_scale": 1.4826,
    "mad_floor": 1.0e-6,
    "edge_columns": 125,
    "valid_lo": 125,
    "valid_hi": 7875,
    "delay_columns": 2,          # tau = 20 ms -> +2 columnas a 100 Hz
    "purge_columns": 256,        # P = 256 muestras (2.56 s)
    "window": 256,
    "train_stride": 1,
    "val_stride": 64,
    "robust_quantile_range": (10.0, 90.0),
    "bandpass": {"l_freq": 40.0, "h_freq": 200.0, "l_trans": 10.0, "h_trans": 20.0, "n_taps": 331},
    "notch": {"freqs": [60.0, 120.0, 180.0], "width_divisor": 200.0, "trans_side": 2.0, "n_taps": 1651},
    "antialias": {"pass_hz": 35.0, "stop_hz": 50.0, "attenuation_db": 60.0, "n_taps": 243},
    "morlet": {"n_freqs": 40, "f_min": 40.0, "f_max": 200.0, "n_cycles": 7.0, "zero_mean": True},
    "batch_size": 128,
    "dropout": 0.1,
    "loss_mse_weight": 0.5,
    "loss_cosine_weight": 0.5,
    "loss_cosine_eps": 1.0e-8,
    "cv_seed_base": 3042,
    "test_seed_bases": [3042, 4042, 5042],
    "early_stopping": {"min_epochs": 15, "patience": 10, "max_epochs": 50, "min_delta": 0.0},
}


def load_tpe_reference_readonly(tpe_dir: str | Path | None = None) -> dict[str, Any]:
    """Lee ./TPE_ECoG/configs/tpe.yaml en modo estrictamente solo lectura si está presente."""
    candidate = Path(tpe_dir) if tpe_dir is not None else PROJECT_ROOT.parent / "TPE_ECoG" / "configs" / "tpe.yaml"
    if candidate.exists():
        import yaml
        with candidate.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    return {}


def resolve_paths(drive_root: str | Path | None = None) -> dict[str, Path]:
    """Resuelve rutas de trabajo: salida exclusiva en ECoG_PixelShuffle_P0 y caché rápida local /content/cache_p0/."""
    in_colab = Path("/content/drive/MyDrive").exists()
    if drive_root is not None:
        out_root = Path(drive_root)
    elif in_colab:
        out_root = DRIVE_ROOT
    else:
        out_root = PROJECT_ROOT

    cache_p0 = Path("/content/cache_p0") if in_colab else (out_root / "cache_p0")
    return {
        "out_root": out_root,
        "resultados": out_root / "01_resultados",
        "checkpoints": out_root / "02_checkpoints_originales",
        "cache_p0": cache_p0,
    }


def resolve_data_dirs(
    comp_dir: str | Path | None = None,
    labels_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Localiza sub{n}_comp.mat y sub{n}_testlabels.mat en solo lectura sin mover datos existentes."""
    env_c = os.environ.get("ECOG_COMP_DIR")
    env_l = os.environ.get("ECOG_LABELS_DIR")
    mydrive = Path("/content/drive/MyDrive")

    def _find_in_mydrive(filename: str) -> Path | None:
        if not mydrive.exists():
            return None
        for pat in (f"*/{filename}", f"*/*/{filename}", f"*/*/*/{filename}", f"*/*/*/*/{filename}"):
            hits = sorted(mydrive.glob(pat))
            if hits:
                return hits[0].parent
        return None

    if comp_dir is not None:
        c_dir = Path(comp_dir)
    elif env_c:
        c_dir = Path(env_c)
    elif (found_c := _find_in_mydrive("sub1_comp.mat")) is not None:
        c_dir = found_c
    else:
        c_dir = (PROJECT_ROOT.parent / "data" / "BCICIV_4_mat").resolve()

    if labels_dir is not None:
        l_dir = Path(labels_dir)
    elif env_l:
        l_dir = Path(env_l)
    elif (found_l := _find_in_mydrive("sub1_testlabels.mat")) is not None:
        l_dir = found_l
    else:
        l_dir = (PROJECT_ROOT.parent / "data" / "true_labels").resolve()

    return c_dir, l_dir


def seed_for(subject: str, fold_or_idx: str | int, base: int) -> int:
    """Convención exacta de TPE_ECoG: base + 5 * índice_sujeto + índice_fold."""
    s_idx = ["S1", "S2", "S3"].index(subject)
    f_idx = P0_PARAMS["block_names"].index(fold_or_idx) if isinstance(fold_or_idx, str) else int(fold_or_idx)
    return int(base + 5 * s_idx + f_idx)


def resolve_device(name: str | None = "auto") -> torch.device:
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_dev_subject(comp_dir: str | Path, subject: str) -> dict[str, np.ndarray]:
    spec = SUBJECT_SPECS[subject]
    path = Path(comp_dir) / f"sub{spec['file_index']}_comp.mat"
    if not path.exists():
        raise FileNotFoundError(f"No se encontró {path}")
    mat = loadmat(path, variable_names=["train_data", "train_dg"])
    ecog = np.asarray(mat["train_data"], dtype=np.float64)
    dg = np.asarray(mat["train_dg"], dtype=np.float64)
    if ecog.shape != (P0_PARAMS["n_samples_dev"], spec["n_channels_raw"]):
        raise ValueError(f"{subject}: train_data tiene forma {ecog.shape}")
    if dg.shape != (P0_PARAMS["n_samples_dev"], 5):
        raise ValueError(f"{subject}: train_dg tiene forma {dg.shape}")
    if not (np.isfinite(ecog).all() and np.isfinite(dg).all()):
        raise ValueError(f"{subject}: valores no finitos en desarrollo")
    return {"ecog": ecog, "dg": dg}


def load_test_subject(comp_dir: str | Path, labels_dir: str | Path, subject: str) -> dict[str, np.ndarray]:
    spec = SUBJECT_SPECS[subject]
    c_path = Path(comp_dir) / f"sub{spec['file_index']}_comp.mat"
    l_path = Path(labels_dir) / f"sub{spec['file_index']}_testlabels.mat"
    for p in (c_path, l_path):
        if not p.exists():
            raise FileNotFoundError(f"No se encontró {p}")
    ecog = np.asarray(loadmat(c_path, variable_names=["test_data"])["test_data"], dtype=np.float64)
    dg = np.asarray(loadmat(l_path, variable_names=["test_dg"])["test_dg"], dtype=np.float64)
    if ecog.shape != (P0_PARAMS["n_samples_test"], spec["n_channels_raw"]):
        raise ValueError(f"{subject}: test_data tiene forma {ecog.shape}")
    if dg.shape != (P0_PARAMS["n_samples_test"], 5):
        raise ValueError(f"{subject}: test_dg tiene forma {dg.shape}")
    if not (np.isfinite(ecog).all() and np.isfinite(dg).all()):
        raise ValueError(f"{subject}: valores no finitos en test")
    return {"ecog": ecog, "glove": np.ascontiguousarray(dg[::P0_PARAMS["decim"]].T)}


def exclude_channels(ecog: np.ndarray, excluded: list[int]) -> tuple[np.ndarray, np.ndarray]:
    kept = np.setdiff1d(np.arange(ecog.shape[1]), np.asarray(excluded, dtype=int))
    return np.ascontiguousarray(ecog[:, kept]), kept


def fit_mad_clip(train_blocks: list[np.ndarray]) -> dict[str, np.ndarray]:
    x = np.concatenate(train_blocks, axis=0)
    median = np.median(x, axis=0)
    mad = P0_PARAMS["mad_scale"] * np.median(np.abs(x - median), axis=0)
    scale = np.where(mad < P0_PARAMS["mad_floor"], P0_PARAMS["mad_floor"], mad)
    k = P0_PARAMS["clip_k"]
    return {"median": median, "mad_scaled": mad, "lower": median - k * scale, "upper": median + k * scale}


def apply_mad_clip(block: np.ndarray, clip: dict[str, np.ndarray]) -> np.ndarray:
    return np.clip(block, clip["lower"], clip["upper"])


def apply_cmr(block: np.ndarray) -> np.ndarray:
    """Referenciación Mediana Común (CMR) espacial instante por instante: esencia exacta de P0."""
    return block - np.median(block, axis=1, keepdims=True)


def split_blocks(arr: np.ndarray, n_blocks: int = 5) -> list[np.ndarray]:
    size = arr.shape[0] // n_blocks
    return [arr[i * size:(i + 1) * size] for i in range(n_blocks)]


def interpolate_glove_cubic_spline(dg_block: np.ndarray) -> np.ndarray:
    """Spline cúbico not-a-knot a 100 Hz por bloque."""
    hold = P0_PARAMS["glove_hold_rows"]
    samples = dg_block[::hold]
    t_knots = np.arange(samples.shape[0], dtype=np.float64) * hold / P0_PARAMS["fs_ecog"]
    t_cols = np.arange(P0_PARAMS["block_columns"], dtype=np.float64) / P0_PARAMS["fs_features"]
    return CubicSpline(t_knots, samples, axis=0, bc_type="not-a-knot")(t_cols).T


@dataclass
class FilterBankP0:
    bandpass: np.ndarray
    notch: np.ndarray
    antialias: np.ndarray
    wavelets: list[np.ndarray]
    freqs: np.ndarray
    decim: int
    _cache: dict = field(default_factory=dict, repr=False)

    def fir_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = ("fir", str(device))
        if key not in self._cache:
            self._cache[key] = {
                n: torch.as_tensor(getattr(self, n), dtype=torch.float64, device=device)
                for n in ("bandpass", "notch", "antialias")
            }
        return self._cache[key]

    def wavelet_ffts(self, device: torch.device, n_fft: int) -> list[tuple[torch.Tensor, int]]:
        key = ("morlet", str(device), n_fft)
        if key not in self._cache:
            self._cache[key] = [
                (torch.fft.fft(torch.as_tensor(w, dtype=torch.complex128, device=device), n=n_fft), (w.size - 1) // 2)
                for w in self.wavelets
            ]
        return self._cache[key]


def build_filter_bank_p0() -> FilterBankP0:
    fs = P0_PARAMS["fs_ecog"]
    fir_kw = dict(filter_length="auto", method="fir", phase="zero", fir_window="hamming", fir_design="firwin", verbose=False)

    bp = P0_PARAMS["bandpass"]
    bandpass = mne.filter.create_filter(None, fs, l_freq=bp["l_freq"], h_freq=bp["h_freq"],
                                         l_trans_bandwidth=bp["l_trans"], h_trans_bandwidth=bp["h_trans"], **fir_kw)

    nt = P0_PARAMS["notch"]
    centers = np.asarray(nt["freqs"], dtype=float)
    half = centers / nt["width_divisor"] / 2.0 + nt["trans_side"]
    notch = mne.filter.create_filter(None, fs, l_freq=centers + half, h_freq=centers - half,
                                     l_trans_bandwidth=nt["trans_side"], h_trans_bandwidth=nt["trans_side"], **fir_kw)

    aa = P0_PARAMS["antialias"]
    n_taps, beta = signal.kaiserord(aa["attenuation_db"], (aa["stop_hz"] - aa["pass_hz"]) / (fs / 2.0))
    n_taps += 1 - n_taps % 2
    antialias = signal.firwin(n_taps, (aa["pass_hz"] + aa["stop_hz"]) / 2.0, window=("kaiser", beta), fs=fs)

    mo = P0_PARAMS["morlet"]
    freqs = np.logspace(np.log10(mo["f_min"]), np.log10(mo["f_max"]), mo["n_freqs"])
    wavelets = mne.time_frequency.morlet(fs, freqs, n_cycles=mo["n_cycles"], zero_mean=mo["zero_mean"])

    for name, k_arr, expected in (("bandpass", bandpass, bp["n_taps"]), ("notch", notch, nt["n_taps"]), ("antialias", antialias, aa["n_taps"])):
        if k_arr.size != expected:
            raise ValueError(f"FIR {name}: {k_arr.size} taps != {expected}")
    return FilterBankP0(bandpass, notch, antialias, list(wavelets), freqs, P0_PARAMS["decim"])


def fft_conv_same(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    length, k = x.shape[-1], h.shape[-1]
    n = next_fast_len(length + k - 1, real=True)
    y = torch.fft.irfft(torch.fft.rfft(x, n=n) * torch.fft.rfft(h, n=n), n=n)
    start = (k - 1) // 2
    return y[..., start:start + length]


def _morlet_power(x: torch.Tensor, bank: FilterBankP0) -> Iterator[torch.Tensor]:
    length = x.shape[-1]
    n = next_fast_len(length + max(w.size for w in bank.wavelets) - 1)
    xf = torch.fft.fft(x, n=n)
    for wf, start in bank.wavelet_ffts(x.device, n):
        y = torch.fft.ifft(xf * wf)[..., start:start + length]
        yield y.real.square() + y.imag.square()


def block_features_p0(x_cmr_block: np.ndarray, bank: FilterBankP0, device: torch.device) -> np.ndarray:
    fir = bank.fir_tensors(device)
    x = torch.as_tensor(np.ascontiguousarray(x_cmr_block.T), dtype=torch.float64, device=device)
    x = fft_conv_same(fft_conv_same(x, fir["bandpass"]), fir["notch"])
    aa = fir["antialias"]
    out = torch.empty((x.shape[0], len(bank.wavelets), x.shape[1] // bank.decim), dtype=torch.float32, device=device)
    for i, power in enumerate(_morlet_power(x, bank)):
        out[:, i] = fft_conv_same(power, aa)[..., ::bank.decim].to(torch.float32)
    return out.cpu().numpy()


def train_column_ranges(val_block: int | None, train_blocks: list[int]) -> dict[int, tuple[int, int]]:
    lo_0, hi_0, purge = P0_PARAMS["valid_lo"], P0_PARAMS["valid_hi"], P0_PARAMS["purge_columns"]
    ranges = {}
    for b in train_blocks:
        lo = lo_0 + (purge if (val_block is not None and b == val_block + 1) else 0)
        hi = hi_0 - (purge if (val_block is not None and b == val_block - 1) else 0)
        ranges[b] = (lo, hi)
    return ranges


def eval_window_starts(lo: int, hi: int, window: int = 256, stride: int = 64) -> np.ndarray:
    starts = list(range(lo, hi - window + 1, stride))
    if starts[-1] != hi - window:
        starts.append(hi - window)
    return np.asarray(starts, dtype=np.int64)


@dataclass
class P0FoldData:
    subject: str
    fold: str
    X: np.ndarray
    Y: np.ndarray
    y_min: np.ndarray
    y_scale: np.ndarray
    x_center: np.ndarray
    x_scale: np.ndarray
    clip_lower: np.ndarray
    clip_upper: np.ndarray
    kept_channels: np.ndarray
    train_index: np.ndarray
    val_block: int | None
    val_starts: np.ndarray | None
    valid_lo: int
    valid_hi: int
    delay: int
    window: int
    n_channels: int
    n_freqs: int

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        return (y_scaled - self.y_min[:, None]) / self.y_scale[:, None]

    def val_target_slice(self) -> slice:
        return slice(self.valid_lo + self.delay, self.valid_hi + self.delay)


@dataclass
class P0TestSegment:
    X: np.ndarray
    y_true: np.ndarray
    starts: np.ndarray
    lo: int
    hi: int


def compute_p0_fold(
    ecog_raw: np.ndarray,
    dg_raw: np.ndarray,
    subject: str,
    fold_name: str | None,
    bank: FilterBankP0 | None = None,
    device: torch.device | None = None,
) -> P0FoldData:
    """Ejecuta el pipeline P0 (con CMR espacial, purga P=256 y escalado sin fuga)."""
    device = resolve_device("auto") if device is None else device
    bank = build_filter_bank_p0() if bank is None else bank
    spec = SUBJECT_SPECS[subject]

    ecog_clean, kept = exclude_channels(ecog_raw, spec["excluded"])
    if fold_name is None:
        val_block = None
        train_blocks = list(range(P0_PARAMS["n_blocks"]))
        fold_label = "FULL_B1_B5"
    else:
        val_block = P0_PARAMS["block_names"].index(fold_name)
        train_blocks = [i for i in range(P0_PARAMS["n_blocks"]) if i != val_block]
        fold_label = fold_name

    raw_blocks = split_blocks(ecog_clean, P0_PARAMS["n_blocks"])
    clip = fit_mad_clip([raw_blocks[b] for b in train_blocks])
    cmr_blocks = [apply_cmr(apply_mad_clip(blk, clip)) for blk in raw_blocks]
    glove_blocks = np.stack([interpolate_glove_cubic_spline(g) for g in split_blocks(dg_raw, P0_PARAMS["n_blocks"])])

    n_freqs, n_ch = len(bank.wavelets), len(kept)
    n_feat = n_ch * n_freqs
    X = np.empty((P0_PARAMS["n_blocks"], n_feat, P0_PARAMS["block_columns"]), dtype=np.float32)
    for b, blk in enumerate(cmr_blocks):
        X[b] = block_features_p0(blk, bank, device).reshape(n_feat, -1)

    tr_ranges = train_column_ranges(val_block, train_blocks)
    x_train = np.concatenate([X[b][:, lo:hi] for b, (lo, hi) in tr_ranges.items()], axis=1).T
    robust = RobustScaler(quantile_range=P0_PARAMS["robust_quantile_range"], unit_variance=True).fit(x_train)
    del x_train

    center = robust.center_.astype(np.float32)[:, None]
    scale = robust.scale_.astype(np.float32)[:, None]
    for b in range(P0_PARAMS["n_blocks"]):
        X[b] -= center
        X[b] /= scale

    delay = P0_PARAMS["delay_columns"]
    y_train = np.concatenate([glove_blocks[b][:, lo + delay:hi + delay] for b, (lo, hi) in tr_ranges.items()], axis=1).T
    minmax = MinMaxScaler(feature_range=(0.0, 1.0)).fit(y_train)
    Y = (glove_blocks * minmax.scale_[None, :, None] + minmax.min_[None, :, None]).astype(np.float32)

    win = P0_PARAMS["window"]
    rows = []
    for b, (lo, hi) in sorted(tr_ranges.items()):
        starts = np.arange(lo, hi - win + 1, P0_PARAMS["train_stride"], dtype=np.int64)
        rows.append(np.stack([np.full_like(starts, b), starts], axis=1))
    tr_index = np.concatenate(rows, axis=0)
    val_starts = eval_window_starts(P0_PARAMS["valid_lo"], P0_PARAMS["valid_hi"], win, P0_PARAMS["val_stride"]) if val_block is not None else None

    return P0FoldData(
        subject=subject, fold=fold_label, X=X, Y=Y,
        y_min=minmax.min_.astype(np.float64), y_scale=minmax.scale_.astype(np.float64),
        x_center=robust.center_.astype(np.float64), x_scale=robust.scale_.astype(np.float64),
        clip_lower=clip["lower"].astype(np.float64), clip_upper=clip["upper"].astype(np.float64),
        kept_channels=kept, train_index=tr_index, val_block=val_block, val_starts=val_starts,
        valid_lo=P0_PARAMS["valid_lo"], valid_hi=P0_PARAMS["valid_hi"], delay=delay,
        window=win, n_channels=n_ch, n_freqs=n_freqs,
    )


def prepare_p0_test_segment(
    test_ecog_raw: np.ndarray,
    test_glove: np.ndarray,
    fold_data: P0FoldData,
    bank: FilterBankP0 | None = None,
    device: torch.device | None = None,
) -> P0TestSegment:
    device = resolve_device("auto") if device is None else device
    bank = build_filter_bank_p0() if bank is None else bank
    spec = SUBJECT_SPECS[fold_data.subject]

    ecog_clean, kept = exclude_channels(test_ecog_raw, spec["excluded"])
    if not np.array_equal(kept, fold_data.kept_channels):
        raise ValueError("Canales de test no coinciden con train")

    clip = {"lower": fold_data.clip_lower, "upper": fold_data.clip_upper}
    cmr_test = apply_cmr(apply_mad_clip(ecog_clean, clip))
    X = block_features_p0(cmr_test, bank, device).reshape(fold_data.n_channels * fold_data.n_freqs, -1)
    X -= fold_data.x_center.astype(np.float32)[:, None]
    X /= fold_data.x_scale.astype(np.float32)[:, None]

    lo = P0_PARAMS["edge_columns"]
    hi = X.shape[1] - P0_PARAMS["edge_columns"]
    delay = P0_PARAMS["delay_columns"]
    y_true = np.ascontiguousarray(test_glove[:, lo + delay:hi + delay], dtype=np.float64)
    starts = eval_window_starts(lo, hi, P0_PARAMS["window"], P0_PARAMS["val_stride"])
    return P0TestSegment(X=X, y_true=y_true, starts=starts, lo=lo, hi=hi)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_p0_cache_fast(fold_data: P0FoldData, cache_dir: str | Path) -> Path:
    """Guarda caché sin compresión en SSD local (/content/cache_p0/) en <1s para evitar cuellos de E/S."""
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{fold_data.subject}_{fold_data.fold}_P0"
    npz_path = out / f"{stem}.npz"
    meta_path = out / f"{stem}_meta.json"
    np.savez(
        npz_path,
        X=fold_data.X, Y=fold_data.Y, y_min=fold_data.y_min, y_scale=fold_data.y_scale,
        x_center=fold_data.x_center, x_scale=fold_data.x_scale,
        clip_lower=fold_data.clip_lower, clip_upper=fold_data.clip_upper,
        kept_channels=fold_data.kept_channels, train_index=fold_data.train_index,
        val_starts=fold_data.val_starts if fold_data.val_starts is not None else np.array([], dtype=np.int64),
    )
    meta = {
        "subject": fold_data.subject, "fold": fold_data.fold, "val_block": fold_data.val_block,
        "valid_lo": fold_data.valid_lo, "valid_hi": fold_data.valid_hi,
        "delay": fold_data.delay, "window": fold_data.window,
        "n_channels": fold_data.n_channels, "n_freqs": fold_data.n_freqs,
        "sha256": _sha256_file(npz_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path


def get_or_compute_p0_fold(
    subject: str, fold_name: str | None, cache_dir: str | Path,
    comp_dir: str | Path, bank: FilterBankP0 | None = None, device: torch.device | None = None,
) -> P0FoldData:
    fold_label = "FULL_B1_B5" if fold_name is None else fold_name
    base = Path(cache_dir)
    stem = f"{subject}_{fold_label}_P0"
    npz_path, meta_path = base / f"{stem}.npz", base / f"{stem}_meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        z = np.load(npz_path)
        vs = z["val_starts"]
        return P0FoldData(
            subject=meta["subject"], fold=meta["fold"], X=z["X"], Y=z["Y"],
            y_min=z["y_min"], y_scale=z["y_scale"], x_center=z["x_center"], x_scale=z["x_scale"],
            clip_lower=z["clip_lower"], clip_upper=z["clip_upper"],
            kept_channels=z["kept_channels"], train_index=z["train_index"],
            val_block=meta["val_block"], val_starts=vs if vs.size > 0 else None,
            valid_lo=meta["valid_lo"], valid_hi=meta["valid_hi"], delay=meta["delay"],
            window=meta["window"], n_channels=meta["n_channels"], n_freqs=meta["n_freqs"],
        )
    dev = load_dev_subject(comp_dir, subject)
    fold_data = compute_p0_fold(dev["ecog"], dev["dg"], subject, fold_name, bank=bank, device=device)
    save_p0_cache_fast(fold_data, base)
    print(f"[P0 + CMR] {subject} {fold_label} calculado y guardado en {npz_path}", flush=True)
    return fold_data
