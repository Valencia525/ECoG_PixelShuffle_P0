"""Suite de pruebas para ablación controlada ECoG_PixelShuffle_P0."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics_plots import (
    compute_5x5_finger_correlation_matrix,
    compute_trajectory_metrics,
    consolidate_global_results,
    mse_cosine_loss,
    overlap_add,
    save_and_plot_5x5_crosstalk,
)
from src.model_pixelshuffle import (
    PixelShuffle1DDepthwise,
    benchmark_inference_latency_ms,
    build_a5_pixelshuffle_for_subject,
    count_parameters,
)
from src.preprocessing_p0 import (
    P0_PARAMS,
    SUBJECT_SPECS,
    apply_cmr,
    build_filter_bank_p0,
    compute_p0_fold,
    exclude_channels,
    load_dev_subject,
    load_test_subject,
    load_tpe_reference_readonly,
    prepare_p0_test_segment,
    resolve_data_dirs,
)
from src.train_eval import DecoupledEarlyStopping, make_coupled_adam, train_cv_fold_1phase


def _synthetic_dev(n_samples: int = 400000, n_channels: int = 62, seed: int = 42):
    rng = np.random.default_rng(seed)
    ecog = rng.normal(0.0, 10.0, size=(n_samples, n_channels)).astype(np.float64) + 15.0
    n_knots = n_samples // 40
    dg_25hz = np.sin(np.linspace(0, 10 * np.pi, n_knots))[:, None] + rng.normal(0, 0.05, size=(n_knots, 5))
    dg = np.repeat(dg_25hz, 40, axis=0).astype(np.float64)
    return ecog, dg


def test_t01_readonly_tpe_alignment_and_raw_data():
    """Valida alineación con TPE_ECoG (solo lectura) e integridad de datos reales."""
    tpe_cfg = load_tpe_reference_readonly()
    if tpe_cfg:
        for s in ("S1", "S2", "S3"):
            assert SUBJECT_SPECS[s]["excluded"] == tpe_cfg["data"]["subjects"][s]["excluded"]
            assert SUBJECT_SPECS[s]["n_channels_used"] == tpe_cfg["data"]["subjects"][s]["n_channels_used"]

    comp_dir, labels_dir = resolve_data_dirs()
    for s in ("S1", "S2", "S3"):
        dev = load_dev_subject(comp_dir, s)
        tst = load_test_subject(comp_dir, labels_dir, s)
        assert dev["ecog"].shape == (400000, SUBJECT_SPECS[s]["n_channels_raw"])
        assert tst["ecog"].shape == (200000, SUBJECT_SPECS[s]["n_channels_raw"])


def test_t02_p0_cmr_and_zero_leakage_bit_for_bit():
    """Valida CMR espacial de P0, ausencia de fuga train/val/test, purga P=256 y ventanas 119/306."""
    blk = np.array([[1.0, 3.0, 10.0], [2.0, 5.0, 9.0]])
    cmr = apply_cmr(blk)
    assert np.allclose(np.median(cmr, axis=1), 0.0)

    ecog_a, dg_a = _synthetic_dev(400000, 62, seed=7)
    ecog_b, dg_b = ecog_a.copy(), dg_a.copy()
    ecog_b[160000:240000] = ecog_b[160000:240000] * 100.0 + 1e4
    ecog_b[200000, 0] = 1e8
    dg_b[160000:240000] += 500.0

    bank = build_filter_bank_p0()
    fa = compute_p0_fold(ecog_a, dg_a, "S1", "B3", bank=bank, device=torch.device("cpu"))
    fb = compute_p0_fold(ecog_b, dg_b, "S1", "B3", bank=bank, device=torch.device("cpu"))

    assert len(fa.val_starts) == 119
    assert np.array_equal(fa.clip_lower, fb.clip_lower)
    assert np.array_equal(fa.x_center, fb.x_center)
    assert np.array_equal(fa.y_min, fb.y_min)
    for b in (0, 1, 3, 4):
        assert np.array_equal(fa.X[b], fb.X[b])
    assert fa.train_index[fa.train_index[:, 0] == 1, 1].max() + 256 <= fa.valid_hi - 256
    assert fa.train_index[fa.train_index[:, 0] == 3, 1].min() >= fa.valid_lo + 256

    rng = np.random.default_rng(1)
    t_seg = prepare_p0_test_segment(rng.normal(0, 5, (200000, 62)), rng.normal(0, 1, (5, 20000)), fa, bank=bank, device=torch.device("cpu"))
    assert len(t_seg.starts) == 306
    assert t_seg.hi - t_seg.lo == 19750


def test_t03_pixelshuffle_icnr_1d_and_parameter_parity():
    """Valida PixelShuffle1DDepthwise, inicialización ICNR 1D (pares idénticos) y progresión exacta de A5."""
    ps = PixelShuffle1DDepthwise(channels=16, kernel_size=3)
    w = ps.proj.weight
    assert w.shape == (32, 1, 3)
    assert torch.equal(w[0::2], w[1::2])  # ICNR 1D exacto

    x = torch.randn(2, 16, 8)
    y = ps(x)
    assert y.shape == (2, 16, 16)

    for subj, expected_m in (("S1", 9.35), ("S2", 28.03), ("S3", 12.71)):
        m = build_a5_pixelshuffle_for_subject(subj)
        params_m = count_parameters(m) / 1e6
        assert abs(params_m - expected_m) < 0.05
        out = m(torch.randn(2, SUBJECT_SPECS[subj]["n_channels_used"] * 40, 256))
        assert out.shape == (2, 5, 256) and torch.isfinite(out).all()


def test_t04_decoupled_early_stopping_and_coupled_adam():
    """Valida Early Stopping desacoplado (nunca sobrescribe mejor ckpt) y Adam L2 acoplada."""
    m = build_a5_pixelshuffle_for_subject("S1")
    opt = make_coupled_adam(m, lr=1.38e-4, weight_decay=2.6e-7)
    assert isinstance(opt, torch.optim.Adam)

    es = DecoupledEarlyStopping(patience=2, min_epochs=2, max_epochs=10)
    es.update(1, 0.50, m)
    es.update(2, 0.65, m)
    best_ep = es.best_epoch
    improved, stop = es.update(3, 0.40, m)
    assert not improved and not stop and es.best_epoch == best_ep and es.best_score == pytest.approx(0.65)
    improved, stop = es.update(4, 0.45, m)
    assert not improved and stop


def test_t05_1phase_train_crosstalk_latency_and_consolidation(tmp_path):
    """Valida entrenamiento 1 fase, pérdida FP32, Overlap-Add, matriz 5x5, latencia y consolidado 3x5."""
    ecog, dg = _synthetic_dev(400000, 62, seed=9)
    fd = compute_p0_fold(ecog, dg, "S1", "B1", bank=build_filter_bank_p0(), device=torch.device("cpu"))
    fd.train_index = fd.train_index[::400]

    old_es = copy.deepcopy(P0_PARAMS["early_stopping"])
    try:
        P0_PARAMS["early_stopping"]["min_epochs"] = 1
        P0_PARAMS["early_stopping"]["patience"] = 1
        P0_PARAMS["early_stopping"]["max_epochs"] = 2
        P0_PARAMS["batch_size"] = 8
        res = train_cv_fold_1phase(fd, seed=3042, device=torch.device("cpu"), use_tf32=False, use_bf16=False)
        assert len(res["history"]) >= 1
    finally:
        P0_PARAMS["early_stopping"] = old_es
        P0_PARAMS["batch_size"] = 128

    y_true = np.sin(np.linspace(0, 8, 500))[None, :].repeat(5, 0) + np.arange(5)[:, None] * 0.1
    y_pred = y_true + 0.05
    mat = compute_5x5_finger_correlation_matrix(y_true, y_pred)
    assert mat.shape == (5, 5)
    c_p, g_p = save_and_plot_5x5_crosstalk(mat, "S1", tmp_path)
    assert c_p.exists() and g_p.exists()

    lat = benchmark_inference_latency_ms(res["model"], 61 * 40, warmup=2, iters=5, device=torch.device("cpu"), use_bf16=False)
    assert lat["latency_mean_ms"] > 0.0

    for s in ("S1", "S2", "S3"):
        (tmp_path / f"{s}_test_summary.json").write_text(json.dumps({
            "subject": s, "test_pearson_5_mean": 0.70, "test_pearson_bci4_mean": 0.72,
            "test_ccc_mean": 0.60, "test_mse_mean": 0.55,
            "mean_pearson_per_finger": {f: 0.70 for f in P0_PARAMS["fingers"]},
        }), encoding="utf-8")
    out = consolidate_global_results(tmp_path)
    assert all(p.exists() for p in out.values())
