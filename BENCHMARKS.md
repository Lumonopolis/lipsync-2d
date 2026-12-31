# lipsync-2d Benchmarks, Architecture & Verification

This document collects the full `lipsync-2d v0.5.0` evaluation tables, singing and rival head-to-head results, quantization checks, noisy/BGM benchmarks, latency and cross-runtime parity measurements, and headless DCC checks.

## 1. Singing & Anime 5-Vowel Head-to-Head (`v0.5.0` Shipped `Q4 + VocalGate v4e` vs Rivals)

Speech-trained lip-sync models routinely snap to closed silence during sustained vocal notes. `v0.5.0` fine-tunes `LipSyncStudent` on CC-BY-4.0 singing corpora (`wik-wav/lem-singing-corpus`, credit `wik_wav`, and `VocalSet 1.1`, Zenodo `1442513`), pairs it with a `~78 KiB` causal `VocalGate v4e` (`66.7K` params, `c=48`, `d=1..32`, trained on public speech/BGM pools plus the same 14 `VocalSet` training singers), and adds direct 15-viseme → 6-class anime vowel decoding (`N/ん, a/あ, i/い, u/う, e/え, o/お`) without consonant-to-vowel collapse.

> **Train-split vs zero-shot disclosure:** On `LEM 200` and `VocalSet 635`, `lipsync-2d v0.5.0` trained on disjoint partitions of the same corpora (`LEM` official `train` key-disjoint from `val`/`test`; `VocalSet` 14 training singers `female1–6, male1–8`, with `female7, male9` validation and `female8, female9, male10, male11` strictly unseen test). `Rhubarb v1.14.0` (`-r phonetic --extendedShapes GHX`) and `tsubaki39/pyoko` (`TonePrism v1`) were evaluated out-of-the-box zero-shot on both singing sets. Only **TIMIT 90-speaker test** (Section 2) is zero-shot for all three systems.

### Shipped end-to-end production pipeline vs raw weights & zero-shot rivals

Evaluated end-to-end through the actual shipped `Q4_g64 + VocalGate v4e` Viterbi pipeline (`denoise="auto"` default and `"on"`; see [eval/results_vocalgate_v4e_gate.json](eval/results_vocalgate_v4e_gate.json)) alongside ungated `FP16` student outputs and rivals on the full `LEM 200` (`39,654` frames) and unseen-4-singer `VocalSet 635` (`225,069` frames) test splits:

| Model / Pipeline | `LEM 200` Clean (`R9` / `A6` / `V5` / Open) | `VocalSet 635` Clean (`R9` / `A6` / `V5` / Open) | `VocalSet 635` `+0 dB` BGM (`R9` / `A6` / `V5` / Open) |
| --- | ---: | ---: | ---: |
| **`lipsync-2d v0.5 Q4+VG v4e` (`auto`, shipped)** | **`0.8310 / 0.9261 / 0.9183`** (`95.6%`) | **`0.8718 / 0.8725 / 0.8826`** (`96.5%`) | **`0.3924 / 0.3897 / 0.4014`** (`60.8%`) |
| **`lipsync-2d v0.5 Q4+VG v4e` (`on`)** | `0.7257 / 0.8859 / 0.8809` (`89.0%`) | `0.8519 / 0.8528 / 0.8601` (`95.3%`) | `0.3749 / 0.3717 / 0.3791` (`59.0%`) |
| `lipsync-2d v0.5 FP16` (raw ungated / `--denoise off`) | `0.8490 / 0.9307 / 0.9219` (`96.7%`) | `0.8997 / 0.9000 / 0.8966` (`99.6%`) | — |
| `lipsync-2d v0.5 Q4+VG v4d` (`e1083ba`, superseded) | `0.8301 / 0.9261 / 0.9181` (`95.7%`) | `0.4846 / 0.4854 / 0.5207` (`39.1%`) | `0.2375 / 0.2366 / 0.2338` (`26.2%`) |
| `tsubaki39/pyoko` (`TonePrism v1`, zero-shot) | `— / 0.5416 / 0.5147` (`94.6%`) | `— / 0.2688 / 0.2714` (`29.9%`) | — |
| Official `Rhubarb v1.14.0` (zero-shot) | `0.2880 / 0.3110 / 0.2699` (`93.0%`) | `0.1949 / 0.1869 / 0.1228` (`77.7%`) | — |

On unseen `VocalSet 635` clean singing, `VocalGate v4e` cuts gate false closure from `60.9%` (`v4d`) to **`3.45%`** (`female8 94.1%`, `female9 97.2%`, `male10 98.1%`, `male11 96.9%` open; predicted silence `14.4%` vs `12.3%` GT), recovering `97%` of raw ungated `FP16` (`0.8997`). At `+0 dB` held-out polyphonic BGM, `v4e` more than doubles active open recall (`26.2% -> 60.8%`; `male10 73.0%`, `male11 76.1%`, `female8 52.3%`, `female9 44.0%`), though quiet/breathy female passages (`breathy 41.2%`, `messa 41.7%`, `trill 41.8%`) remain partially gated (`35.4%` gate false closure overall at `+0 dB`).

### Held-out singing corpora (`v0.4.0` vs `v0.5.0` raw student ceiling, `R9` and `R9→anime6`)

Raw ungated student outputs (`eval/results_v05_singing_and_rivals.json`) isolate the backbone gain from `v0.4.0` to `v0.5.0`:

| Singing Split | `lipsync-2d v0.4.0` (`R9` / `R9→A6` / Open %) | `lipsync-2d v0.5.0` (`R9` / `R9→A6` / Open %) | Delta (`R9` / `R9→A6`) |
| --- | ---: | ---: | ---: |
| **`lem-singing-corpus` Official Val** (`24` EN+JA takes, `4,759` frames) | `0.315 / 0.318` (`61.8%` open, `40.1%` sil) | **`0.857 / 0.874` (`98.4%` open, `7.3%` sil vs `6.8%` GT)** | **+54.1 / +55.6 pts** |
| **`lem-singing-corpus` Key-Disjoint Test** (`200` takes: 100 EN + 100 JA, `39,654` frames) | `0.325 / 0.366` (`63.8%` open, `39.8%` sil) | **`0.848 / 0.892` (`96.7%` open, `8.6%` sil vs `8.6%` GT)** | **+52.3 / +52.6 pts** |
| **`VocalSet 1.1` Unseen 4 Singers** (`female8/9, male10/11`, `635` clips, `225,069` frames) | `0.236 / 0.234` (`43.4%` open, `60.5%` sil) | **`0.901 / 0.901` (`99.6%` open, `11.7%` sil vs `12.3%` GT)** | **+66.6 / +66.7 pts** |

### Direct 6-class anime vowel comparison vs `tsubaki39/pyoko` (`TonePrism v1`, `1.57 MiB` GGUF)

Evaluated identically across all vowel and silence/bilabial closure frames (`N, a, i, u, e, o`; `pyoko` decoded via `pyoko-web` at 50 Hz aligned centers; `lipsync-2d` decoded via `viseme15_probs_to_anime6`; TIMIT evaluated zero-shot on the first 90 unique speakers in the test split):

| Benchmark (All-6 F1 / Vowel-5 F1 / Closure %) | `pyoko` (`TonePrism v1`) | `lipsync-2d v0.4` | `lipsync-2d v0.5` (FP16) | `lipsync-2d v0.5` (`Q4_g64`, raw) |
| --- | ---: | ---: | ---: | ---: |
| **`lem-singing-corpus` Val — All (`3,817` frames)** | `0.496 / 0.403` (`93.1%`) | `0.350 / 0.334` (`98.9%`) | **`0.922 / 0.908` (`97.8%`)** | **`0.933 / 0.921` (`98.1%`)** |
| **`lem-singing-corpus` Val — JA (`2,103` frames)** | `0.663 / 0.471` (`93.1%`) | `0.282 / 0.154` (`100.0%`) | **`0.980 / 0.981` (`97.5%`)** | **`0.985 / 0.990` (`97.5%`)** |
| **`lem-singing-corpus` Val — EN (`1,714` frames)** | `0.498 / 0.400` (`93.0%`) | `0.432 / 0.434` (`97.2%`) | **`0.925 / 0.912` (`98.1%`)** | **`0.930 / 0.917` (`99.1%`)** |
| **TIMIT Speech `0 st` (`90` spk, `8,505` frames)** | `0.663 / 0.655` (`82.3%`) | `0.704 / 0.671` (`93.8%`) | **`0.714 / 0.680` (`94.6%`)** | **`0.714 / 0.681` (`94.5%`)** |
| **TIMIT Speech `+4 st` (`90` spk, `8,505` frames)** | `0.605 / 0.587` (`79.0%`) | `0.610 / 0.572` (`92.1%`) | **`0.625 / 0.586` (`93.3%`)** | **`0.625 / 0.585` (`93.3%`)** |

### Scope & runtime trade-offs vs `tsubaki39/pyoko v0.6.0` (`pyoko-web`, `TonePrism v1`)

`tsubaki39/pyoko v0.6.0` (MIT/Apache-2.0, `1.53M`-param causal Conv1D in `1.57 MiB` `Q8_0` GGUF bundled inside a `1.70 MiB` Rust/WASM `AudioWorklet` + C FFI) targets **real-time continuous Live2D/VRM streaming** from live TTS or microphone audio, whereas `lipsync-2d v0.5.0` targets **offline and real-time 2D animation keyframing, singing/MV production, and DCC pipelines**. Measured head-to-head in Node.js on the same Mac M4 Max CPU:

| Dimension | `tsubaki39/pyoko v0.6.0` (`TonePrism v1`) | `lipsync-2d v0.5.0` (`Q4_g64 + VocalGate v4e`) |
| --- | --- | --- |
| **Streaming lookahead & cadence** | **`10 ms` (`1` tick), `100 Hz` continuous** | `40 ms`, `50 Hz` (`20 ms` frame) |
| **All-in-one WASM payload** | **`1.70 MiB`** (`pyoko.wasm` incl. `1.57 MiB` GGUF) | `1.96 MiB` (`35.3 KiB` SIMD128 WASM + `1.93 MiB` `.ls2d`) |
| **Node WASM speed (4 s EN/JA speech)** | `165–190 ms` (`21.6–23.8×` RT, `10 ms` streaming) | **`105–110 ms` offline (`37×` RT)** / `170–294 ms` 20 ms chunks |
| **Real studio singing (*Cortéz — Feel*, `6.9 s` vocal stem)** | `53.6%` open; `speech` gate slams mouth shut (`open=0.00`) for **`1.04 s`** mid-sustained note (`4.44–5.48 s`, `"cry"`) | **`70.8%` open** (`61.4%` vocal / `0.0%` intro on full polyphonic mix); holds sustained `"cry"` (`3.98–5.04 s` `a`/`D`) cleanly |
| **Japanese 5-vowel speech (`ja_demo.wav`)** | `85.7%` open, smooth continuous Live2D/VRM curves (`91.5%` open-vowel agreement with `lipsync-2d`) | `73.0%` open with crisp bilabial/consonant closures for discrete exposure sheets |
| **Viseme vocabulary & languages** | 5 vowels + bilabial closure + `open`/`form` (ZH/JA/EN); no `f/v` (`G`), `l` (`H`), or 9-shape charts | **9 Rhubarb/Preston Blair + 15 Oculus + 6 anime cards** across **7 languages** (EN/ES/FR/DE/ZH/KO/JA) |
| **Native integrations & bridges** | **Rust crate (`pyoko`), C ABI (`pyoko-c`), `AudioWorklet` (`pyoko-web`)** | **Blender 4.3–5.2+ GPv3, Krita 5.x, OpenUtau/SynthV/UTAU/VOCALOID scores, 12 exports, OpenToonz CLI, `--denoise`** |

If you only need ultra-low-latency (`10 ms` lookahead) live streaming of continuous Live2D/VRM mouth curves in Rust, C, or a Web `AudioWorklet` on spoken ZH/JA/EN audio, `pyoko` is lighter and simpler. For singing audio, full 9-shape/15-viseme consonant accuracy (`f/v`, `l`, `p/b/m`), vocal-synth score import, or offline Blender/Krita/OpenToonz/AE/Live2D/AviUtl keyframing, `lipsync-2d v0.5.0` holds a large measured margin.

## 2. Human-Annotated TIMIT Phonemes (Zero Teacher Overlap vs `Rhubarb v1.14.0`)

Evaluated zero-shot across `90` distinct balanced speakers (`45` Male / `45` Female, 1 utterance per speaker from `kylelovesllms/timit_asr` official `test` split, hand-annotated 61-phone timestamps mapped to the 9 Rhubarb shapes `X, A–H`), comparing `lipsync-2d v0.5.0` (`6.55 MiB` FP16 ONNX) against `v0.4.0` and **Official Rhubarb Lip Sync `v1.14.0`** (`-r phonetic --extendedShapes GHX`, see [eval/bench_timit_rhubarb.py](eval/bench_timit_rhubarb.py) and [eval/results_timit_rhubarb.json](eval/results_timit_rhubarb.json)):

| Metric (Human-Annotated TIMIT Test, 45M/45F speakers) | `lipsync-2d v0.5` (Raw / Viterbi) | `lipsync-2d v0.4` (Raw / Viterbi) | Official `Rhubarb v1.14.0` | `v0.5` vs Rhubarb |
| --- | ---: | ---: | ---: | ---: |
| **9-Rhubarb Macro-F1** ↑ | **0.619 / 0.618** | 0.615 / 0.616 | 0.432 | **+18.7 / +18.6 pts (1.43×)** |
| **9-Rhubarb Weighted-F1** ↑ | **0.670 / 0.667** | 0.666 / 0.663 | 0.493 | **+17.8 / +17.4 pts** |
| **Bilabial `A` (`p, b, m`) F1** ↑ | **0.576 / 0.565** | 0.557 / 0.555 | 0.323 | **+25.3 / +24.2 pts (1.78×)** |
| **Labiodental `G` (`f, v`) F1** ↑ | **0.596 / 0.607** | 0.565 / 0.568 | 0.583 | **+1.3 / +2.4 pts** |
| **Lateral `H` (`l`) F1** ↑ | **0.578 / 0.588** | 0.589 / 0.615 | 0.283 | **+29.5 / +30.5 pts (2.08×)** |
| **Boundary Onset MAE** ↓ | **18.76 ms / 25.31 ms** | 19.07 ms / 25.22 ms | 44.55 ms | **-57.9% / -43.2%** |
| **Silence FP (Jaw-Flap)** ↓ | **5.75% / 6.58%** | 5.36% / 5.70% | 32.53% | **-82.3% / -79.8%** |
| **Female / Male Macro-F1 (0 st, raw)** ↑ | **0.621 (F) / 0.617 (M)** | 0.611 (F) / 0.619 (M) | 0.427 (F) / 0.438 (M) | **+19.4 (F) / +17.9 (M) pts** |
| **High-Pitch `+4` Semitones Macro-F1 (rel. drop)** ↑ | **0.521 (`-15.89%`) / 0.522 (`-15.50%`)** | 0.496 (`-19.36%`) / 0.490 (`-20.36%`) | 0.344 (`-20.40%`) | **+17.7 / +17.8 pts** |
| **High-Pitch `+4` Semitones Female Macro-F1 (raw)** ↑ | **0.493** | 0.466 | 0.277 | **+21.5 pts (1.78×)** |

## 3. Speaker-Disjoint 7-Language Speech Test Split (3,600 Utterances)

Evaluated on `3,600` strictly speaker-disjoint official test utterances (`1,500` LibriSpeech `test-clean` + `2,100` Google FLEURS `test`, aligned via `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, see [eval/results.json](eval/results.json)):

| Metric | `lipsync-2d v0.5` | `lipsync-2d v0.4` | uLipSync-style MFCC |
| --- | ---: | ---: | ---: |
| **9-Rhubarb Macro-F1** ↑ | **0.731** | 0.736 | 0.271 |
| **9-Rhubarb Weighted-F1** ↑ | **0.856** | 0.859 | 0.542 |
| **15-Oculus Macro-F1 / Weighted-F1** ↑ | **0.713 / 0.826** | 0.718 / 0.829 | — |
| **Bilabial `A` (`p, b, m`) F1** ↑ | **0.728** | 0.733 | 0.131 |
| **Labiodental `G` (`f, v`) F1** ↑ | **0.648** | 0.656 | 0.054 |
| **Lateral `H` (`l`) F1** ↑ | **0.680** | 0.685 | 0.064 |
| **Boundary Onset MAE** ↓ | **11.66 ms** | 11.49 ms | 21.63 ms |
| **High-Pitch (`+4` semitones) Relative Drop** ↓ | **4.54%** | 4.59% | — |
| **Dedicated Room-Noise / Silence FP** ↓ | **0.00%** (`2.45%` overall) | 0.00% (`1.93%` overall) | 8.25% overall |

Per-language 9-Rhubarb Macro-F1 on the 3,600-utterance speech test split (`v0.5` vs `v0.4`):

| Language | `es` | `en` | `fr` | `de` | `zh` | `ko` | `ja` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v0.5.0`** | **0.791** | **0.747** | **0.702** | **0.683** | **0.672** | **0.668** | **0.601** |
| `v0.4.0` | 0.791 | 0.756 | 0.702 | 0.683 | 0.672 | 0.668 | 0.611 |

## 4. Quantization Gate (`FP16` vs `Q8_g64` vs `Q4_g64` on `v0.5.0`)

Pointwise matrices (`pw1`, `pw2`) use symmetric group-64 scales (`< 0.005` max regression gate), while stem, depthwise convolutions, layer norms, and output heads stay FP16. Evaluated with `NumpyLipSyncModel` on the matched first-90 unique TIMIT speaker slice from Section 1 (`eval/results_v05_singing_and_rivals.json`; note that Section 2 uses the 45M/45F balanced TIMIT slice under ONNX Runtime):

| Precision | `.ls2d` Size | TIMIT `0 st` R9 Vit (Δ) | TIMIT `0 st` A6 (Δ) | TIMIT `+4 st` R9 Vit (Δ) | TIMIT `+4 st` A6 (Δ) | LEM Val A6 (Δ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`FP16`** | `6.50 MiB` | `0.6149` (ref) | `0.7140` (ref) | `0.5280` (ref) | `0.6250` (ref) | `0.9216` (ref) |
| **`Q8_g64`** | `3.43 MiB` | `0.6161` (`+0.0012`) | `0.7142` (`+0.0002`) | `0.5276` (`-0.0004`) | `0.6265` (`+0.0015`) | `0.9219` (`+0.0003`) |
| **`Q4_g64` (default)** | **`1.85 MiB`** (`1.93 MiB` w/ `VG v4e`) | **`0.6207` (`+0.0058`)** | **`0.7144` (`+0.0004`)** | **`0.5232` (`-0.0048`)** | **`0.6253` (`+0.0003`)** | **`0.9327` (`+0.0111`)** |

## 5. Shipped BGM Gate (`VocalGate v4e`) & Noisy Dialogue Robustness (`--denoise auto | on | off`)

### Shipped `Q4_g64 + VocalGate v4e` production-pipeline gate (`eval/results_vocalgate_v4e_gate.json`)

`VocalGate v4e` runs whenever `denoise != "off"` (gating activation on `denoise_strength > 0` was empirically disproved: `39–69%` of pure-BGM tracks have `denoise_strength == 0.0`, which exploded `Canon104` FP `2.46% -> 33.66%`, `Hard104` `3.38% -> 41.36%`, and broke `Hikari.wav` breaks `116/116 -> 0/116`):

| Suite / Metric | `v4d` (`e1083ba`, `auto`) | **`v4e` (`auto`, shipped)** | **`v4e` (`on`)** |
| --- | ---: | ---: | ---: |
| **Pure BGM FP — `Hard104` / `Canon104` / `Val100` / `Legacy3`** | `3.38%` / `2.46%` / `1.22%` / `0.00%` | **`2.50%` / `3.37%` / `2.01%` / `0.00%`** | `2.40%` / `3.30%` / `1.93%` / `0.00%` |
| **`TIMIT90` — Clean / `+4 st` R9 Macro-F1** | `0.6331` / `0.5178` | `0.6325` / `0.5176` | `0.6192` / `0.5058` |
| **`TIMIT90` — `+5 dB` (`silFP`) / `0 dB` (`silFP`)** | `0.5319 (24.9%)` / `0.4559 (24.4%)` | `0.5308 (25.3%)` / `0.4519 (25.7%)` | `0.5198 (20.1%)` / `0.4580 (22.3%)` |
| **Full songs — `Cortez` / `Rxbyn` (`intro / voc` open)** | `0.0/48.6%` / `0.0/31.5%` | **`0.0/61.4%` / `0.0/45.0%`** | `0.0/58.2%` / `0.0/28.1%` |
| **Full song — `CHiAKi` (`ch1 / brk / ch2` open)** | `99.3% / 4.0% / 97.8%` | `88.3% / 12.3% / 99.3%` | `88.3% / 12.3% / 99.3%` |
| **`5.5 s` Re-entry — `Canon104+LEM 0 dB` (`med / p90 / >300 ms`)** | `60 / 454 ms / 12.5%` (`0` miss) | **`40 / 140 ms / 9.7%`** (`1` miss) | `40 / 204 ms / 9.7%` (`1` miss) |
| **`5.5 s` Re-entry — `Hard104+LEM 0 dB` (`med / p90 / >300 ms`)** | `60 / 120 ms / 8.7%` (`0` miss) | **`40 / 120 ms / 4.8%`** (`0` miss) | `40 / 120 ms / 4.8%` (`0` miss) |
| **Cold `Hikari.wav` (`intro/v1/brk/v2`) / `inst.wav` FP** | `55/55, 6/151, 116/116, 24/159` / `0.0%` | **`55/55, 5/151, 114/116, 19/159` / `0.0%`** | `55/55, 8/151, 114/116, 30/159` / `0.0%` |

- **Residual `v4e` tradeoffs:** `Canon104` pure-BGM FP nudged `2.46% -> 3.37%` and `Val100` `1.22% -> 2.01%` (offset by `Hard104 3.38% -> 2.50%`, leaving the 208-track `Canon+Hard` mean flat at `2.94%` vs `2.92%`); `CHiAKi` shifted `ch1/brk` from `99.3%/4.0%` to `88.3%/12.3%`; quiet or breathy female singing buried at `+0 dB` polyphonic BGM remains partially closed (`female9 44.0%`, `breathy 41.2%`). Use `--denoise off` on clean unaccompanied tracks to bypass VocalGate completely.

### Adaptive Mel-Wiener frontend ablation (pre-VocalGate baseline)

Measured on the unchanged robust Mel frontend and noise-aware Viterbi decoder without VocalGate (`v0.4.0` weights, [eval/bench_noisy_bgm.py](eval/bench_noisy_bgm.py) and [eval/results_noisy_bgm.json](eval/results_noisy_bgm.json)), calibrated on a disjoint 30-speaker `dev` split (`pink_hvac`, OpenAIR `flute`, `tuba`) and evaluated untouched on a disjoint 60-speaker held-out `test` split (`cafe_ambient`, `drums`, `trumpet`, `viola`):

| Split / Condition | `off` (F1 / Sil-FP) | `auto` (F1 / Sil-FP) | `on` (F1 / Sil-FP) | Notes |
| --- | ---: | ---: | ---: | --- |
| **Clean TIMIT (all 90 spk)** | `0.6157` | **`0.6157`** (`0.0000` Δ) | — | Zero regression (`strength = 0`) |
| **Dev (30 spk) · `+10 dB`** | `0.5111` / `25.5%` | **`0.5156` / `19.3%`** | `0.5145` / **`11.1%`** | `-24%` to `-56%` jaw-flap FP |
| **Dev (30 spk) · `+5 dB`** | `0.4713` / `29.4%` | **`0.4801` / `17.5%`** | **`0.4835` / `14.1%`** | MAE `42.8 → 41.5 / 41.1 ms` |
| **Dev (30 spk) · `0 dB`** | `0.4276` / `33.3%` | `0.4274` / **`19.2%`** | `0.4256` / **`16.3%`** | `-42%` to `-51%` jaw-flap FP |
| **Dev Pure BGM FP** | `49.3%` | **`26.7%`** | **`24.7%`** | `pink_hvac 14.7→2.7%`, `flute 39.3→10.0%`, `tuba 94.0→67.3%` / `61.3%` |
| **Held-Out Test (60 spk) · Clean** | `0.6331` / `6.0%` | **`0.6331` / `6.0%`** | `0.6181` / `5.6%` | Zero regression on clean speech |
| **Held-Out Test · `+10 dB`** | `0.5203` / `26.3%` | **`0.5203` / `23.1%`** | `0.5181` / **`17.5%`** | `-12%` (`auto`) / `-33%` (`on`) Sil-FP |
| **Held-Out Test · `+5 dB`** | `0.4814` / `30.0%` | `0.4793` / **`24.4%`** | `0.4665` / **`21.0%`** | MAE `42.6 → 40.9 / 40.4 ms` |
| **Held-Out Test · `0 dB`** | `0.4255` / `30.9%` | **`0.4309` / `25.6%`** | `0.4243` / **`22.7%`** | `+0.54 pts` F1, `-17%` / `-26%` Sil-FP |
| **Held-Out Pure BGM FP** | `29.8%` | `30.2%` | **`23.5%`** | `on` only: `drums 4.7→0.0%`, `trumpet 26.0→18.0%`, `viola 88.7→74.7%` |

## 6. Runtime Footprint, Latency & Cross-Runtime Parity (`v0.5.0`)

| Runtime / Artifact | Payload Size | Latency (ms / 20 ms frame) | Parity Check |
| --- | ---: | ---: | --- |
| **Browser SIMD128 WASM (`lipsync2d_simd.wasm` + `Q4_g64 + VG v4e` `.ls2d`)** | **`36.2 KB` (`35.3 KiB`) + `1.93 MiB`** | **`0.38–0.47 ms`** (`42–53×` RT desktop & 3× DPR mobile) | **`24/24` (`100.0%`)** exact 4-way cue match vs Python/C11/Blender (`max |v15| = 1.10e-5`, `max |vg| = 5.36e-7`) |
| **`onnx/lipsync_student_offline_fp32.onnx`** | `13.05 MiB` | `0.100 ms` (ORT CPU) | Py↔TS `9.54e-6` r9 / `1.03e-5` v15 / `100.0%` argmax |
| **`onnx/lipsync_student_streaming_fp32.onnx`** | `13.03 MiB` | `1.579 ms` (ORT CPU) | Py↔TS `9.06e-6` r9 / `100.0%` argmax |
| **`onnx/lipsync_student_offline_fp16.onnx`** | `6.55 MiB` | `0.107 ms` (ORT CPU) | Py↔TS `4.14e-3` FP16 ULP / `100.0%` argmax |
| **`onnx/lipsync_student_streaming_fp16.onnx`** | `6.54 MiB` | `1.870 ms` (ORT CPU) | Py↔TS `6.44e-3` FP16 ULP / `100.0%` argmax |
| **`onnx/lipsync_student_offline_int8.onnx`** | `3.57 MiB` | `0.086 ms` (ORT CPU) | — |
| **Blender Extension ZIP (`blender-lipsync-2d-v0.5.0.zip`)** | **`1.87 MB` (`1.79 MiB`)** | `~0.14 s` / 10 s audio (Pure NumPy) | **`24/24` (`100.0%`)** exact cue match vs Python `Q4_g64 + VG v4e` |
| **Krita Docker ZIP (`krita-lipsync-2d-v0.5.0.zip`)** | **`1.91 MB` (`1.82 MiB`, macOS build)** | `~0.05 s` (macOS Accelerate) / `~0.30 s` (portable C11) / 10 s | **`24/24` (`100.0%`)** exact cue match vs Python/Blender/WASM; real macOS Krita 5.3.3 `exit=0` verified |

Frontend and robust denoise parity (`features.py` ↔ `mel.ts`) holds to `3.73e-9` for speech-gated RMS normalization, `3.58e-6` for causal Slaney Log-Mel, and `3.58e-7` for adaptive robust Mel, with `100.0%` hard/soft mask match and exact Viterbi cue match across Python and TypeScript.

## 7. Architecture & 12-Format DCC Verification

Both the Python (`python/lipsync_2d/features.py`) and TypeScript (`packages/lipsync-2d-web/src/mel.ts`) frontends normalize 16 kHz mono audio to `-18 dBFS` above a `-46 dBFS` speech gate (`+20 dB` max cap), apply the optional adaptive HPF (`95–170 Hz`) and dual-floor Mel-Wiener suppressor (`denoise="auto"|"on"|"off"`), and extract causal 80-bin Slaney Log-Mel frames (`25 ms` periodic Hann, `10 ms` hop, 512 FFT, `64–7800 Hz`, `(logMel + 6.0) / 4.0`). The 10-block causal ConvNeXt-TCN (`3.41M` params, `channels=288`, `kernel_size=5`, `dilations=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16)`, `40 ms` lookahead, zero GRU ops) runs identically across PyTorch, ONNX, pure NumPy, C11, and SIMD128 WASM.

The vocal-synth score parsers (`python/lipsync_2d/scores.py` and `packages/lipsync-2d-web/src/scores.ts`) share identical parsing logic for OpenUtau `.ustx`, Synthesizer V `.svp`, UTAU `.ust`, VOCALOID `.vsqx`, and `.lab` files, including hiragana/katakana, romaji, ARPABET, and multi-track selection.

End-to-end verification covers every host and export target (`eval/verify_dcc_imports.py`, `eval/verify_studio_v2.py`, and `python/tests/`):

- `blender-lipsync-2d-v0.5.0.zip` (`SPDX:GPL-3.0-or-later`) passes `blender --command extension validate` and clean `--factory-startup` install in Blender 5.2.1 LTS, baking both melodic singing audio (`sing_demo.wav`, `45` keys) and `.ustx` vocal scores (`sakura_demo.ustx`, `26` keys) onto Grease Pencil v3 with zero external dependencies.
- `krita-lipsync-2d-v0.5.0.zip` passes `PluginImporter` structure checks, runs the bundled `Q4_g64` C11 engine without NumPy, matches NumPy cues 100% across all four built-in audio clips, and parses `.ustx`/`.svp`/`.ust`/`.vsqx`/`.lab` scores directly (GitHub Release CI builds macOS `.dylib`, Linux `.so`, and Windows `.dll` into the release ZIP via `--native-libs-dir`).
- Live2D Cubism `.motion3.json` exports valid Cubism 3 `Meta` counters (`CurveCount`, `TotalSegmentCount`, `TotalPointCount`) with `ParamMouthOpenY`, `ParamMouthForm`, and optional `--live2d-vowels` (`ParamA`–`ParamO`), while AviUtl / PSDToolKit `.lab` writes 100-nanosecond integer timestamps in Rhubarb or Japanese 5-vowel (`a, i, u, e, o, sil`) labels.
- OpenToonz and Tahoma2D drop-in CLI support accepts Rhubarb flags (`-r phonetic`, `--extendedShapes`, `--machineReadable`, `--quiet`, `-o`) directly.
- Headless Blender 5.2 LTS `.py`, Godot 4 `.tres`, After Effects ES3 `.jsx`, Moho / OpenToonz `.dat`, Spine 4.2 JSON, and Unity `.anim` all verify with exact `32`-key Python ↔ TypeScript parity on `hello_studio.wav` (`v0.5.0` FP16 ONNX), and the Browser Studio verifies all 12 downloads plus transparent RGBA PNG `.zip` across desktop (`1280×900`) and mobile (`390×844`, 3× DPR) in Chromium Playwright (`qa/frontend-review.json`, `Q4_g64` `.ls2d`).

## Reproducing all checks

```bash
pytest -q
cd packages/lipsync-2d-web && npm test && cd ../..
PYTHONPATH=.:python python eval/verify_py_ts_parity.py \
  --wav web/public/samples/hello_studio.wav \
  --offline-onnx path/to/lipsync_student_offline_fp32.onnx \
  --streaming-onnx path/to/lipsync_student_streaming_fp32.onnx
PYTHONPATH=.:python python eval/verify_dcc_imports.py --onnx path/to/lipsync_student_offline_fp16.onnx
PYTHONPATH=.:python python eval/bench_timit_rhubarb.py --onnx path/to/lipsync_student_offline_fp16.onnx
PYTHONPATH=.:python python eval/verify_studio_v2.py
```
