"""Arquitectura A5-PixelShuffle (Ablación Controlada sobre A5 de TPE_ECoG) + ICNR 1D + Latencia A100."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn

from .preprocessing_p0 import P0_PARAMS, SUBJECT_SPECS


def icnr_1d_init_(conv: nn.Conv1d, upscale_factor: int = 2) -> None:
    """Inicialización ICNR 1D para eliminar artefactos checkerboard desde la época 1.

    Para Conv1d depthwise (C -> 2C, groups=C), replica el mismo sub-kernel (C, 1, K)
    entre los `upscale_factor` sub-canales temporales contiguos de cada canal.
    """
    out_ch, in_per_group, k = conv.weight.shape
    if out_ch % upscale_factor != 0:
        raise ValueError(f"out_channels ({out_ch}) debe ser múltiplo de {upscale_factor}")
    sub_weight = torch.empty((out_ch // upscale_factor, in_per_group, k), dtype=conv.weight.dtype)
    nn.init.kaiming_normal_(sub_weight, nonlinearity="linear")
    with torch.no_grad():
        conv.weight.copy_(sub_weight.repeat_interleave(upscale_factor, dim=0))


class ChannelLayerNorm(nn.Module):
    """LayerNorm sobre canales: (B, C, T) -> (B, T, C) -> LN -> (B, C, T)."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ConvNormAct(nn.Module):
    """Conv1d sin sesgo (conserva longitud) -> ChannelLayerNorm -> GELU -> Dropout."""

    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=kernel, padding=padding, dilation=dilation, bias=False)
        self.norm = ChannelLayerNorm(c_out)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.conv(x))))


class PixelShuffle1DDepthwise(nn.Module):
    """Sub-Pixel Convolution 1D depthwise (factor 2) con inicialización ICNR 1D."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.channels = channels
        self.upscale_factor = 2
        self.proj = nn.Conv1d(
            channels,
            2 * channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
            bias=False,
        )
        icnr_1d_init_(self.proj, upscale_factor=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        y = self.proj(x)
        # Reordenamiento sub-píxel temporal: (B, 2C, T) -> (B, C, 2, T) -> (B, C, T, 2) -> (B, C, 2T)
        return y.view(b, c, 2, t).permute(0, 1, 3, 2).contiguous().view(b, c, t * 2)


class DecoderLevelPS(nn.Module):
    """Nivel del Decoder idéntico a A5 (Up -> Concat -> Conv), reemplazando ConvTranspose1d por PixelShuffle1D."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, kernel: int, dropout: float = 0.1):
        super().__init__()
        self.up = PixelShuffle1DDepthwise(in_ch, kernel_size=3)
        self.block = ConvNormAct(in_ch + skip_ch, out_ch, kernel=kernel, dilation=1, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-1] != skip.shape[-1]:
            raise ValueError(f"Longitud tras PixelShuffle ({x.shape[-1]}) != skip ({skip.shape[-1]})")
        return self.block(torch.cat([x, skip], dim=1))


class A5PixelShuffleAblationNet(nn.Module):
    """A5 de TPE_ECoG con progresión original de canales/kernels/dilataciones y PixelShuffle1DDepthwise."""

    def __init__(
        self,
        n_inputs: int,
        base_filters: int,
        kernel_size: int,
        encoder_levels: int = 5,
        n_outputs: int = 5,
        window: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_inputs = int(n_inputs)
        self.base_filters = int(base_filters)
        self.kernel_size = int(kernel_size)
        self.encoder_levels = int(encoder_levels)
        self.n_outputs = int(n_outputs)
        self.window = int(window)
        self.dropout = float(dropout)

        # Progresión exacta extraída de TPE_ECoG/src/ecog_tpe/space.py
        f, k, levels = self.base_filters, self.kernel_size, self.encoder_levels
        channels = [f, f, 2 * f, 4 * f, 8 * f, 8 * f][:levels + 1]
        enc_channels = channels[1:]
        enc_kernels = [7, 7] + [k] * (levels - 2)
        enc_dilations = [1, 2, 3, 1, 2][:levels]
        dec_channels = enc_channels[::-1]
        dec_kernels = enc_kernels[::-1]

        self.stem = ConvNormAct(self.n_inputs, channels[0], kernel=3, dilation=1, dropout=self.dropout)

        self.encoder = nn.ModuleList()
        c_in = channels[0]
        for c_out, ker, dil in zip(enc_channels, enc_kernels, enc_dilations):
            self.encoder.append(ConvNormAct(c_in, c_out, kernel=ker, dilation=dil, dropout=self.dropout))
            c_in = c_out

        self.pool = nn.MaxPool1d(2)

        self.decoder = nn.ModuleList()
        in_ch = enc_channels[-1]
        for skip_ch, out_ch, ker in zip(reversed(enc_channels), dec_channels, dec_kernels):
            self.decoder.append(DecoderLevelPS(in_ch, skip_ch, out_ch, kernel=ker, dropout=self.dropout))
            in_ch = out_ch

        self.head = nn.Conv1d(in_ch, self.n_outputs, kernel_size=1)

        self.spec = {
            "stem_channels": channels[0],
            "encoder_channels": enc_channels,
            "encoder_kernels": enc_kernels,
            "encoder_dilations": enc_dilations,
            "decoder_channels": dec_channels,
            "decoder_kernels": dec_kernels,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.flatten(1, 2)
        if x.shape[1] != self.n_inputs or x.shape[-1] != self.window:
            raise ValueError(f"Entrada {tuple(x.shape)} inválida; esperada (B, {self.n_inputs}, {self.window})")

        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for enc_block in self.encoder:
            x = enc_block(x)
            skips.append(x)
            x = self.pool(x)

        for dec_block, skip in zip(self.decoder, reversed(skips)):
            x = dec_block(x, skip)

        return self.head(x)


def build_a5_pixelshuffle_for_subject(subject: str) -> A5PixelShuffleAblationNet:
    spec = SUBJECT_SPECS[subject]
    return A5PixelShuffleAblationNet(
        n_inputs=spec["n_channels_used"] * P0_PARAMS["morlet"]["n_freqs"],
        base_filters=spec["base_filters"],
        kernel_size=spec["kernel_size"],
        encoder_levels=spec["encoder_levels"],
        n_outputs=len(P0_PARAMS["fingers"]),
        window=P0_PARAMS["window"],
        dropout=P0_PARAMS["dropout"],
    )


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def benchmark_inference_latency_ms(
    model: nn.Module,
    n_inputs: int,
    window: int = 256,
    warmup: int = 50,
    iters: int = 500,
    device: torch.device | None = None,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Mide latencia por ventana (ms) usando torch.cuda.Event tras warm-up."""
    dev = next(model.parameters()).device if device is None else device
    model.eval()
    x = torch.randn(1, n_inputs, window, device=dev)
    amp_enabled = (dev.type == "cuda" and use_bf16 and torch.cuda.is_bf16_supported())

    for _ in range(warmup):
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _ = model(x)

    if dev.type == "cuda":
        torch.cuda.synchronize()
        timings = []
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            starter.record()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                _ = model(x)
            ender.record()
            torch.cuda.synchronize()
            timings.append(float(starter.elapsed_time(ender)))
    else:
        timings = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            timings.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings, dtype=np.float64)
    return {"latency_mean_ms": float(arr.mean()), "latency_std_ms": float(arr.std())}
