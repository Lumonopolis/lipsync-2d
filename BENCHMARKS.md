# lipsync-2d Benchmarks, Architecture & Verification

Full evaluation reports, architecture specs, noisy/BGM robustness benchmarks, latency/parity measurements, and DCC import verification for `lipsync-2d`.

## 1. Head-to-Head on Human-Annotated TIMIT Phonemes (Zero Teacher Overlap)

Evaluated zero-shot across `90` distinct balanced speakers (`45` Male / `45` Female, 1 utterance per speaker, covering every female speaker in the official TIMIT test split `kylelovesllms/timit_asr`, human hand-annotated 61-phone timestamps mapped to the 9 Rhubarb shapes `X, A–H`), comparing `lipsync-2d` (`6.55 MB` FP16 ONNX) directly against **Official Rhubarb Lip Sync `v1.14.0`** (`-r phonetic --extendedShapes GHX`, see [eval/bench_timit_rhubarb.py](eval/bench_timit_rhubarb.py) and [eval/results_timit_rhubarb.json](eval/results_timit_rhubarb.json)):

| Metric (Human-Annotated TIMIT Test, 90 distinct speakers) | `lipsync-2d` (Raw / Viterbi) | Official `Rhubarb v1.14.0` | Delta (Raw / Viterbi) |
| --- | ---: | ---: | ---: |
| **9-Rhubarb Macro-F1** ↑ | **0.615 / 0.616** | 0.432 | **+18.3 / +18.4 pts (1.42×)** |
| **9-Rhubarb Weighted-F1** ↑ | **0.666 / 0.663** | 0.493 | **+17.3 / +17.0 pts** |
| **Bilabial `A` (`p, b, m`) F1** ↑ | **0.557 / 0.555** | 0.323 | **+23.4 / +23.2 pts (1.73×)** |
| **Labiodental `G` (`f, v`) F1** ↑ | 0.565 / 0.568 | **0.583** | -1.8 / -1.5 pts |
| **Lateral `H` (`l`) F1** ↑ | **0.589 / 0.615** | 0.283 | **+30.6 / +33.2 pts (2.08×)** |
| **Boundary Onset MAE** ↓ | **19.07 ms / 25.22 ms** | 44.55 ms | **-57.2% / -43.4%** |
| **Silence FP (Jaw-Flap)** ↓ | **5.36% / 5.70%** | 32.53% | **-83.5% / -82.5%** |
| **Female / Male Macro-F1 (0 st)** ↑ | **0.611 (F) / 0.619 (M)** | 0.427 (F) / 0.438 (M) | **+18.5 pts (F) / +18.1 pts (M)** |
| **High-Pitch `+4` Semitones Macro-F1 (rel. drop)** ↑ | **0.496 (`-19.36%`)** | 0.344 (`-20.40%`) | **+15.2 pts** |
| **High-Pitch `+4` Semitones Female Macro-F1** ↑ | **0.466** | 0.277 | **+18.9 pts (1.68×)** |

## 2. Speaker-Disjoint 7-Language Official Test Set (3,600 Utterances)

Trained exclusively on `27,427` strictly `train`-split utterances from 100% commercially permissive corpora (LibriSpeech `train-clean-100` CC-BY-4.0, Google FLEURS 7 languages CC-BY-4.0, Mozilla Common Voice 19 `ja/fr/de/es/zh-CN` CC0-1.0, Zeroth-Korean CC-BY-4.0) and evaluated on `3,600` strictly speaker-disjoint official test utterances (`1,500` LibriSpeech `test-clean` + `2,100` Google FLEURS `test`, aligned via `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, see [eval/results.json](eval/results.json)):

| Metric | `lipsync-2d` (3.41M Pure ConvNeXt-TCN) | uLipSync-style MFCC Baseline | Delta |
| --- | ---: | ---: | ---: |
| **9-Rhubarb Macro-F1** ↑ | **0.736** | 0.271 | **+46.6 pts (2.72×)** |
| **9-Rhubarb Weighted-F1** ↑ | **0.859** | 0.542 | **+31.7 pts** |
| **15-Oculus Macro-F1 / Weighted-F1** ↑ | **0.718 / 0.829** | — | — |
| **Bilabial `A` (`p, b, m`) F1** ↑ | **0.733** | 0.131 | **+60.2 pts (5.60×)** |
| **Labiodental `G` (`f, v`) F1** ↑ | **0.656** | 0.054 | **+60.2 pts (12.09×)** |
| **Lateral `H` (`l`) F1** ↑ | **0.685** | 0.064 | **+62.1 pts (10.72×)** |
| **Boundary Onset MAE** ↓ | **11.49 ms** | 21.63 ms | **-46.9%** |
| **High-Pitch (`+4` semitones) Relative Drop** ↓ | **4.59%** | — | `<5%` target |
| **Silence FP (overall / dedicated room-noise)** ↓ | **1.93% / 0.00%** | 8.25% / — | **-76.6%** |

Per-language 9-Rhubarb Macro-F1 (official speaker-disjoint `test` splits):

| Language | `es` | `en` | `fr` | `de` | `zh` | `ko` | `ja` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Macro-F1** | **0.791** | **0.756** | **0.702** | **0.683** | **0.672** | **0.668** | **0.611** |

## 3. Adaptive Noisy & BGM Dialogue Robustness (`--denoise auto | on | off`)

Calibrated strictly on a disjoint `30`-speaker `dev` split with `pink_hvac`, OpenAIR `flute`, and `tuba` distractors, then evaluated untouched on the strictly disjoint `60`-speaker held-out `test` split with unseen `cafe_ambient`, `drums`, `trumpet`, and `viola` beds (see [eval/bench_noisy_bgm.py](eval/bench_noisy_bgm.py) and [eval/results_noisy_bgm.json](eval/results_noisy_bgm.json)):

| Split / Condition | `off` (F1 / Sil-FP) | `auto` (F1 / Sil-FP) | `on` (F1 / Sil-FP) | Notes |
| --- | ---: | ---: | ---: | --- |
| **Clean TIMIT (all 90 spk)** | `0.6157` | **`0.6157`** (`0.0000` Δ) | — | Zero regression (`strength = 0`) |
| **Dev (30 spk) · `+10 dB`** | `0.5111` / `25.5%` | **`0.5156` / `19.3%`** | `0.5145` / **`11.1%`** | `-24%` to `-56%` jaw-flap FP |
| **Dev (30 spk) · `+5 dB`** | `0.4713` / `29.4%` | **`0.4801` / `17.5%`** | **`0.4835` / `14.1%`** | MAE `42.8 → 41.5 / 41.1 ms` |
| **Dev (30 spk) · `0 dB`** | `0.4276` / `33.3%` | `0.4274` / **`19.2%`** | `0.4256` / **`16.3%`** | `-42%` to `-51%` jaw-flap FP |
| **Dev Pure BGM FP** | `49.3%` | **`26.7%`** | **`24.7%`** | `pink_hvac 14.7→2.7%`, `flute 39.3→10.0%`, `tuba 94.0→67.3%` (`auto`) / `61.3%` (`on`) |
| **Held-Out Test (60 spk) · Clean** | `0.6331` / `6.0%` | **`0.6331` / `6.0%`** | `0.6181` / `5.6%` | Zero regression on clean speech |
| **Held-Out Test · `+10 dB`** | `0.5203` / `26.3%` | **`0.5203` / `23.1%`** | `0.5181` / **`17.5%`** | `-12%` (`auto`) / `-33%` (`on`) Sil-FP |
| **Held-Out Test · `+5 dB`** | `0.4814` / `30.0%` | `0.4793` / **`24.4%`** | `0.4665` / **`21.0%`** | MAE `42.6 → 40.9 / 40.4 ms` |
| **Held-Out Test · `0 dB`** | `0.4255` / `30.9%` | **`0.4309` / `25.6%`** | `0.4243` / **`22.7%`** | `+0.54 pts` F1, `-17%` / `-26%` Sil-FP |
| **Held-Out Pure BGM FP** | `29.8%` | `30.2%` | **`23.5%`** | `on` only: `drums 4.7→0.0%`, `trumpet 26.0→18.0%`, `viola 88.7→74.7%` (`auto` unchanged; `cafe 0.0→1.3%`) |

Clean studio LibriSpeech male English (`30.3–47.0 dB` SNR), Japanese (`30.6 dB`), and Spanish (`29.6 dB`) samples all evaluate `denoise_strength = 0.000` in `auto` mode (100% identical cues to `off`). Honest limit: pitched bowed strings (`viola`) overlapping 250–3600 Hz human formants remain difficult for zero-ML spectral filters compared to stationary noise, percussion, flute, or sub-bass beds.

## 4. ONNX Footprint, Latency & Python ↔ TypeScript Parity

| Variant | Size | CPU Latency (ms / 20 ms frame) | Py ↔ TS Argmax Match (Max Logit Diff) |
| --- | ---: | ---: | ---: |
| `offline_fp32` | 13.05 MB | 0.164 ms | 100.0% (`6.91e-6`) |
| `streaming_fp32` | 13.03 MB | 2.318 ms | 100.0% (`6.68e-6`) |
| **`offline_fp16`** | **6.55 MB** | **0.121 ms** | **100.0%** (`5.13e-3` FP16 ULP) |
| **`streaming_fp16`** | **6.54 MB** | **1.851 ms** | **100.0%** (`7.03e-3` FP16 ULP) |
| `offline_int8` | 3.57 MB | 0.088 ms | — |
| `streaming_int8` | 3.55 MB | 1.099 ms | — |

- **48 kHz WASM Streaming Latency (`eval/bench_web_streaming.mjs`):** `1.21–1.82 ms` mean / `1.53–2.70 ms` p95 per 20 ms frame (**`11–16.6×` real-time**) on continuous 128-sample AudioWorklet chunks using `streaming_fp16`.
- **Frontend & Robust Denoise Parity (`features.py` ↔ `mel.ts`):** Speech-gated RMS norm `3.73e-9`, causal Slaney Log-Mel `3.58e-6`, adaptive robust Mel `3.58e-7` max abs diff, `100.0%` hard/soft mask match, and `100.0%` exact Viterbi cue match across Python and TypeScript.
- **Zero-Dependency Native Plugin Backends (Pure-NumPy & C11, `v0.4.0`):**
  - **Pure-NumPy (`python/lipsync_2d/numpy_infer.py`, Blender 4.3–5.2+):** Vectorized BLAS/strided-slice `CausalConvNeXt` + pure-NumPy RIFF WAV (8/16/24/32-bit PCM, IEEE float32/64, EXTENSIBLE) + Kaiser-sinc resampler. Parity vs `lipsync_student_offline_fp32.onnx`: `7.15e-6` (`viseme15`), `6.44e-6` (`rhubarb9`), `7.15e-7` (`mouth_curves`); **100.0% exact cue match** across EN/JA/ES/phoneme-sweep clips (`auto`/`off`). 10 s CPU inference: **`73.7 ms` min / `138.4 ms` median** (`72–135×` real-time). Universal Blender Extension ZIP: **`6.33 MB` (`6.04 MiB`)**.
  - **Zero-NumPy C11 (`plugins/krita-lipsync-2d/csrc/lipsync2d_native.c`, Krita 5.x):** Stock Krita 5.3.3 embeds Python 3.13 without NumPy; our `66 KB` C11 shared library reads the same `.npz` via Python stdlib `zipfile`. Parity vs `lipsync_student_offline_fp32.onnx`: `4.53e-6` (`viseme15`), `4.29e-6` (`rhubarb9`), `5.36e-7` (`mouth_curves`); **100.0% exact cue match** across all 12/12 demo cases (`auto`/`off`/`on`). 10 s CPU inference: **`34.5–45.6 ms` min / `52.6–56.7 ms` median** on macOS Apple Accelerate (`cblas_sgemm`), **`278.0 ms` min / `303.4 ms` median** in the zero-BLAS portable C11 fallback used on Linux/Windows. Universal Krita Docker ZIP: **`6.36 MB` (`6.07 MiB`)**.

## 5. Architecture & 11-Format Production DCC Verification

- **Frontend (`python/lipsync_2d/features.py` & `packages/lipsync-2d-web/src/mel.ts`):** Speech-gated RMS normalization (`-18 dBFS` above `-46 dBFS`, `+20 dB` max cap) → adaptive HPF (`95–170 Hz`) + dual-floor Mel-Wiener suppressor (`denoise="auto"|"on"|"off"`) → causal 16 kHz mono 80-bin Slaney Log-Mel spectrogram (`25 ms` periodic Hann, `10 ms` hop, 512 FFT, `64–7800 Hz`, `(logMel + 6.0) / 4.0`).
- **Student (`python/lipsync_2d/model.py`):** 10-block Pure Causal ConvNeXt-TCN (`3.41M` params, `channels=288`, `kernel_size=5`, `dilations=(1,2,4,8,16,1,2,4,8,16)`, 5.0 s receptive field, `40 ms` bounded lookahead, zero GRU ops). Outputs 50 Hz predictions for 15 Oculus visemes, 9 Rhubarb shapes (`X, A–H`), and 3 continuous mouth curves (`jawOpen`, `lipRound`, `lipClose`).
- **Headless & Parser Verification (`eval/verify_dcc_imports.py` + `eval/verify_studio_v2.py`):**
  - **Blender 5.2.1 LTS Extension (`plugins/blender-lipsync-2d`):** passes `blender --command extension validate` and clean `--factory-startup` install (`bpy.ops.extensions.package_install_files`) with zero external deps; live bake verified on VSE Sound Strip + Grease Pencil v3 `Time Offset` (`FIX` mode + `tree_node_filter`, `34/34` exact ONNX-FP32 cues, `CONSTANT` Slotted Actions keyframes), 3D Mesh Shape Keys (`viseme_X..H` + `jaw_open`/`lip_round`/`lip_close` + Oculus), and Armature Pose Bone (`rhubarb_viseme`).
  - **Krita 5.3.3 Docker (`plugins/krita-lipsync-2d`):** passes Krita's official `PluginImporter` (`Import Python Plugin from File...`), runs natively inside Krita 5.3.3 GUI (`Python 3.13.5`, `numpy` unloaded) with `doc.audioTracks()` auto-detection, registered `LipSync 2D` docker, `34/34` exact animated keyframes + held-frame playback + clean re-bake, and fresh-wrapper-safe node identity (`uniqueId()` / `==`).
  - **Blender 5.2 LTS `.py` exporter:** headless execution passes (`BLENDER_OK`, Py + TS, Slotted Actions `CONSTANT` keyframes).
  - **Godot 4.7:** headless resource load passes (`GODOT_OK`, Py + TS `.tres`).
  - **After Effects `.jsx`:** strict ES3 ExtendScript executes cleanly in Node VM mock host (`app.beginUndoGroup`, `KeyframeInterpolationType.HOLD` Time Remapping + `MarkerValue`, Py + TS).
  - **Moho / OpenToonz `.dat`:** valid `MohoSwitch1` monotonic frame switch table (Rhubarb `X, A–H` and Preston Blair `rest, MBP, etc, E, AI, O, U, FV, L`, Py + TS).
  - **Spine 2D `4.2.00` JSON:** valid skeleton, slot, skin attachments, and stepped attachment timeline (Py + TS).
  - **Unity `.anim` YAML:** valid `%YAML 1.1` AnimationClip with stepped `Infinity` / `tangentMode: 103` curves (Py + TS).
  - **Transparent PNG Sequence `.zip`:** verified via `zipfile.testzip() == None` and PIL RGBA alpha inspection (`512×512` transparent frames + edited `cues.json`) in Chromium Playwright (`qa/frontend-review.json`).

## Reproducing All Checks

```bash
pytest -q
cd packages/lipsync-2d-web && npm test && cd ../..
PYTHONPATH=.:python python eval/verify_py_ts_parity.py \
  --wav web/public/samples/hello_studio.wav \
  --offline-onnx path/to/lipsync_student_offline_fp32.onnx \
  --streaming-onnx path/to/lipsync_student_streaming_fp32.onnx
PYTHONPATH=.:python python eval/verify_dcc_imports.py
PYTHONPATH=.:python python eval/bench_noisy_bgm.py --openair-dir /path/to/openair
PYTHONPATH=.:python python eval/verify_studio_v2.py
node eval/bench_web_streaming.mjs
```
