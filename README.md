# ECoG_PixelShuffle_P0 — Ablación Controlada: `P0 + A5-PixelShuffle` vs. Tesis `P0 + A5`

**Autor:** Joel Valencia San Roman (GitHub: [@Valencia525](https://github.com/Valencia525))  
**Licencia:** [MIT](LICENSE)

Proyecto experimental independiente y reproducible optimizado para **GPU NVIDIA A100 (Google Colab)** para aislar de forma científicamente justa el impacto de reemplazar `ConvTranspose1d` (*depthwise*) por **`PixelShuffle1DDepthwise` con inicialización ICNR 1D** sobre el pipeline **P0** y los hiperparámetros ganadores por sujeto de `./TPE_ECoG`.

## Regla de Ablación Controlada
* **Idéntico a la tesis (`TPE_ECoG`):** preprocesamiento **P0** (QC `S1-c54`, `S2-c20/c37`, `S3-c49`, recorte MAD $\pm 25\hat{\sigma}$, **CMR espacial**, FIR `40–200 Hz` + Notch `60/120/180 Hz`, 40 Morlet, decimación `100 Hz`, $\pm 125$ recorte de borde, purga $P=256$, spline cúbico $\tau = 20\text{ ms}$, `RobustScaler(10,90)` + `MinMaxScaler([0,1])`), hiperparámetros ganadores por sujeto (`S1: k5,L5,f64`, `S2: k7,L5,f96`, `S3: k7,L5,f64`), pérdida híbrida (`0.5*MSE + 0.5*(1-cos)`), optimizador **Adam (L2 acoplada)**, protocolo de **1 sola fase** (`E_min=15, patience=10, E_max=50`) y *Overlap-Add*.
* **Único cambio arquitectónico:** `ConvTranspose1d` (*depthwise*) $\longrightarrow$ `PixelShuffle1DDepthwise` (`Conv1d(C, 2C, k=3, groups=C)` + **ICNR 1D** + intercalado sub-píxel `(B, 2C, T) -> (B, C, 2T)`).

## Estructura
```text
ECoG_PixelShuffle_P0/
├── exploracion_arquitectura/
│   └── exploracion_de_arquitectura.md
├── src/
│   ├── preprocessing_p0.py
│   ├── model_pixelshuffle.py
│   ├── train_eval.py
│   └── metrics_plots.py
├── tests/
│   └── test_pixelshuffle_p0.py
├── 01_resultados/
├── 02_checkpoints_originales/
├── notebooks/
│   └── run_pixelshuffle_p0.ipynb
├── LICENSE
├── .gitignore
└── README.md
```

## Ejecución Rápida
* **Pruebas unitarias (`pytest`):**
  ```bash
  cd ECoG_PixelShuffle_P0
  python -m pytest -v
  ```
* **Notebook Colab A100:** abre `notebooks/run_pixelshuffle_p0.ipynb` (Bloques `0` a `4` por sujeto con caché rápida en `/content/cache_p0/`, precisión mixta **BF16 + TF32** y guardado directo en Drive).

## Citas
```bibtex
@software{valencia2026ecog_pixelshuffle_p0,
  author       = {Valencia San Roman, Joel},
  title        = {{ECoG\_PixelShuffle\_P0}: Controlled Ablation of Depthwise PixelShuffle 1D with ICNR Initialization for ECoG Decoding},
  year         = {2026},
  url          = {https://github.com/Valencia525/ECoG_PixelShuffle_P0},
  license      = {MIT}
}
```
