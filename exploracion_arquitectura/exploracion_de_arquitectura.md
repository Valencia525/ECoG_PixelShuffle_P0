# Exploración de Arquitectura: `A5` (`ConvTranspose1d`) vs. `A5-PixelShuffle` (`PixelShuffle1DDepthwise` + ICNR 1D)

## 1. Objetivo de la Ablación Controlada
Este documento técnico acompaña al proyecto `ECoG_PixelShuffle_P0` y aísla exclusivamente el efecto de sustituir el operador de sobremuestreo temporal del *Decoder* en la arquitectura ganadora **A5** del Trabajo Terminal (`TPE_ECoG`), manteniendo invariantes:
- El preprocesamiento espectral **P0** (con CMR espacial, 40 wavelets de Morlet, decimación a 100 Hz, purga $P=256$ y escalado estricto sin fuga).
- Los hiperparámetros ganadores por sujeto extraídos de `./TPE_ECoG`:
  - **S1 (`A5 k5 L5 f64`):** `lr = 1.38e-4`, `weight_decay = 2.60e-7`, `dropout = 0.1`, `batch_size = 128`
  - **S2 (`A5 k7 L5 f96`):** `lr = 5.16e-5`, `weight_decay = 9.43e-7`, `dropout = 0.1`, `batch_size = 128`
  - **S3 (`A5 k7 L5 f64`):** `lr = 5.10e-5`, `weight_decay = 2.39e-6`, `dropout = 0.1`, `batch_size = 128`
- La progresión exacta de canales y kernels verificada en `./TPE_ECoG/src/ecog_tpe/space.py`:
  - `stem_channels = f`, `encoder_channels = [f, 2f, 4f, 8f, 8f]`, `decoder_channels = [8f, 8f, 4f, 2f, f]`
  - `encoder_kernels = [7, 7, k, k, k]`, `decoder_kernels = [k, k, k, 7, 7]`
  - `dilations = [1, 2, 3, 1, 2]`, `ChannelLayerNorm`, `GELU`, `Dropout(0.1)` y orden `Up -> Concat -> Conv`.

---

## 2. Comparativa Técnica de Operadores de Sobremuestreo

| Aspecto | `A5` Original (`TPE_ECoG`) | `A5-PixelShuffle` (Este Experimento) |
|---|---|---|
| **Operador en *Decoder*** | `nn.ConvTranspose1d(C, C, kernel_size=4, stride=2, padding=1, groups=C, bias=False)` | `PixelShuffle1DDepthwise(C)`: `nn.Conv1d(C, 2C, kernel_size=3, padding=1, groups=C, bias=False)` + reordenamiento `(B, 2C, T) -> (B, C, 2T)` |
| **Parámetros por nivel** | $4 \cdot C$ | $6 \cdot C$ ($\Delta = +2C$ por nivel) |
| **Causa de *checkerboard*** | Solapamiento desigual cuando el tamaño de kernel no es divisible entre el *stride* o por gradientes asimétricos en posiciones pares/impares | Eliminado en diseño: convolución estándar con *stride=1* y mapeo biyectivo sub-píxel $(2c, 2c+1) \leftrightarrow (2t, 2t+1)$ |
| **Inicialización en época 0** | Aleatoria (Kaiming uniforme estándar de PyTorch) | **ICNR 1D**: cada par de filtros $(2c, 2c+1)$ se inicializa idéntico (`repeat_interleave(2, dim=0)`) |
| **Proyección puntual `1x1`** | `head = Conv1d(f, 5, kernel_size=1)` + mezcla puntual implícita en cada `ConvNormAct` tras `concat` | Conserva exactamente `head = Conv1d(f, 5, kernel_size=1)` y mezcla en `ConvNormAct` tras `concat` |

---

## 3. Inicialización ICNR 1D (*Initialized to Convolution Nearest Neighbor Resize*)
Para cada nivel del *Decoder* con $C$ canales de entrada, la capa previa al *shuffle* tiene forma de pesos $W \in \mathbb{R}^{2C \times 1 \times 3}$ (convolución *depthwise* `groups=C`).
1. Se inicializa un tensor base $W_{\text{sub}} \in \mathbb{R}^{C \times 1 \times 3}$ mediante `kaiming_normal_`.
2. Se replica cada filtro sobre sus dos sub-canales temporales:
   $$W[2c] = W[2c + 1] = W_{\text{sub}}[c] \quad \forall c \in \{0, \dots, C-1\}$$
3. Al aplicar el reordenamiento `(B, C, 2, T) -> (B, C, T, 2) -> (B, C, 2T)`, en la época 0 las muestras en instantes pares ($2t$) e impares ($2t+1$) comparten exactamente la misma respuesta filtrada, evitando ruido de alta frecuencia (*checkerboard*) al inicio de la optimización mientras permite que ambos sub-filtros se especialicen durante el entrenamiento.

---

## 4. Auditoría de Parámetros vs. Tesis (`A5` Original)
Conteo verificado frente a `TPE_ECoG/src/ecog_tpe/models.py`:
* **S1 (`k5, L5, f64`, 61 canales = 2440 entradas):** `A5` = `9.35 M` parámetros | `A5-PixelShuffle` $\approx$ `9.35 M` (+`3,584` parámetros en los 5 niveles del *Decoder*).
* **S2 (`k7, L5, f96`, 46 canales = 1840 entradas):** `A5` = `28.03 M` parámetros | `A5-PixelShuffle` $\approx$ `28.03 M` (+`5,376` parámetros).
* **S3 (`k7, L5, f64`, 63 canales = 2520 entradas):** `A5` = `12.71 M` parámetros | `A5-PixelShuffle` $\approx$ `12.71 M` (+`3,584` parámetros).

---

## 5. Optimización en NVIDIA A100 y Medición de Latencia
* **Precisión numérica:** *Forward/backward* en **BF16** (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`) + **TF32** (`allow_tf32=True`), con pérdida híbrida y acumuladores de métricas (`Pearson`, `CCC`, `MSE`) estrictamente en **FP32**.
* **Benchmark de latencia:** Medición por ventana `(1, C*40, 256)` con `torch.cuda.Event(enable_timing=True)` y `torch.cuda.synchronize()` tras 50 iteraciones de *warm-up*, reportando media y DE sobre 500 ventanas.

---

## 6. Bitácora de Resultados de Ablación (Se completa tras correr `run_pixelshuffle_p0.ipynb`)
* **Línea base `P0 + A5` (`b1b5_fixed`, Tesis):** `S1 = 0.6723`, `S2 = 0.5490`, `S3 = 0.7796`, Global `r = 0.6669`, `CCC = 0.5759`, `MSE = 0.6257`.
* **Resultados `P0 + A5-PixelShuffle`:** consultar `01_resultados/global_comparison_vs_thesis.csv` y `01_resultados/S{1,2,3}_pruning_registry.json` al concluir la ejecución en Colab A100.
