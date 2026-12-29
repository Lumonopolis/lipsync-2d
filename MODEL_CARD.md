---
license: apache-2.0
pipeline_tag: audio-classification
library_name: lipsync-2d
language:
  - en
  - es
  - fr
  - de
  - ko
  - zh
  - ja
tags:
  - audio
  - lip-sync
  - viseme
  - vocaloid
  - singing
  - anime
  - rhubarb
  - live2d
  - onnx
  - wasm
  - 2d-animation
---

# lipsync-2d (v0.5.0)

Real-time causal streaming 2D lip-sync and viseme prediction model (`3.41M` parameters, `1.85 MiB` `Q4_g64` `.ls2d` / `6.55 MiB` FP16 ONNX, Apache-2.0) built for both 7-language spoken dialogue and sustained Vocaloid or anime singing. It runs inside a `27 KB` (`26.5 KiB`) browser WebAssembly SIMD128 kernel (`0.38–0.47 ms`/frame), `<2 MB` offline Blender and Krita plugins, Python CLI/NumPy, and ONNX Runtime.

## Model overview

The network is a 10-block pure causal ConvNeXt-TCN (`channels=288`, `kernel_size=5`, `dilations=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16)`) with a 5.0-second receptive field, `lookahead_frames=2` (`40 ms` bounded lookahead), and zero recurrent or GRU ops.

Audio enters at 16 kHz mono, passes through speech-gated RMS normalization (`-18 dBFS` target above a `-46 dBFS` gate, `+20 dB` max cap) and an optional adaptive speech-band HPF (`95–170 Hz`) plus dual-floor Mel-Wiener suppressor (`--denoise auto|on|off`), and is converted into an 80-bin causal Slaney Log-Mel spectrogram (`25 ms` periodic Hann window, `10 ms` hop, 512 FFT, `64–7800 Hz`, fixed scaling `(logMel + 6.0) / 4.0`).

At `50 Hz` (`20 ms` per frame), the model outputs three aligned heads:
- `viseme15_logits`: 15 canonical Oculus visemes (`sil, PP, FF, TH, DD, kk, CH, SS, nn, RR, aa, E, ih, oh, ou`), also decoded directly into 6 Japanese/anime vowel shapes (`N/ん, a/あ, i/い, u/う, e/え, o/お`) without consonant-to-vowel collapse.
- `rhubarb9_logits`: 9 Rhubarb mouth shapes (`X, A, B, C, D, E, F, G, H`) with lateral `/l/` mapped directly to `H`.
- `mouth_curves`: 3 continuous sigmoid curves in `[0, 1]` (`jawOpen, lipRound, lipClose`).

## Training data and distillation

`v0.5.0` fine-tunes the `v0.4` CausalConvNeXt backbone on 100% commercially permissive (CC0-1.0 / CC-BY-4.0) speech and singing corpora, using strictly disjoint official splits:

- **7-language speech (`27,427` train / `3,481` val / `3,600` test):** LibriSpeech `train-clean-100` / `dev-clean` / `test-clean` (CC-BY-4.0), Google FLEURS across `en, es, fr, de, zh, ko, ja` (CC-BY-4.0), Mozilla Common Voice 19 `ja, fr, de, es, zh-CN` (CC0-1.0), and Zeroth-Korean (CC-BY-4.0). Teacher alignments come from `facebook/wav2vec2-xlsr-53-espeak-cv-ft` with an audited 392-token IPA mapping, energy-VAD midpoint-span CTC blank expansion, `±4.5` semitone pitch warping, gain/noise/SpecAugment perturbations, and 12% synthetic silence and room-noise negatives.
- **English and Japanese singing (`wik-wav/lem-singing-corpus`, CC-BY-4.0, credit `wik_wav`):** Official UTAU `train` partition held key-disjoint from both the 24-take official `validation` split and a 200-take (`100` EN + `100` JA) key-disjoint test split, mapped directly from ground-truth singing phoneme timestamps (`ph_seq` / `ph_dur`) with sustained vowel-hold augmentation.
- **Human singing techniques (`VocalSet 1.1`, Zenodo `1442513`, CC-BY-4.0):** 14 training singers (`1,514` clips), 2 validation singers (`255` clips), and 4 strictly unseen test singers (`female8, female9, male10, male11`, `635` clips, `225,069` frames) across straight, vibrato, belt, breathy, vocal fry, trill, and scale techniques.

## Evaluation summary

### 1. Singing benchmarks (`v0.5.0` vs `v0.4.0` and `tsubaki39/pyoko` TonePrism v1)

- **`wik-wav/lem-singing-corpus` official validation (`24` EN+JA takes):**
  - 9-Rhubarb Macro-F1: **`0.8566`** (`R9→anime6`: `0.8742`) vs `v0.4.0` `0.3152` (`0.3184`, **`+54.1 / +55.6 pts`**), with `98.4%` vowel open recall (`7.3%` predicted silence vs `6.8%` ground truth; `v0.4.0` predicted `40.1%` silence).
  - Direct 6-class anime vowel Macro-F1 (`v15 → N, a, i, u, e, o`, 3,817 vowel/closure frames): **`0.9216`** on `FP16` (`JA=0.980`, `EN=0.925`, `99.8%` open, `97.8%` closure) and **`0.9327`** on `Q4_g64` (`JA=0.985`, `EN=0.930`, `99.8%` open, `98.1%` closure), vs `pyoko` `0.4962` (`+42.5 pts`) and `v0.4.0` `0.3503`.
- **`wik-wav/lem-singing-corpus` key-disjoint test (`200` takes: `100` EN + `100` JA, `39,654` frames):**
  - 9-Rhubarb Macro-F1 **`0.8482`** (`v0.4.0`: `0.3248`, **`+52.3 pts`**); `R9→anime6` **`0.8921`** (`v0.4.0`: `0.3663`, **`+52.6 pts`**); `96.7%` vowel open recall (`8.6%` predicted silence vs `8.6%` ground truth).
- **`VocalSet 1.1` strictly unseen 4 singers (`635` clips, `225,069` frames):**
  - 9-Rhubarb Macro-F1 **`0.9012`** (`v0.4.0`: `0.2356`, **`+66.6 pts`**); `R9→anime6` **`0.9012`** (`v0.4.0`: `0.2342`, **`+66.7 pts`**); **`99.6%`** vowel open recall (`11.7%` predicted silence vs `12.3%` ground truth).

### 2. Human-annotated TIMIT phonemes (zero-shot, 90 balanced 45M/45F speakers)

Evaluated zero-shot on `kylelovesllms/timit_asr` official `test` split (hand-annotated 61-phone timestamps, zero training or teacher overlap):

- **9-Rhubarb Macro-F1 (raw / Viterbi):** **`0.619 / 0.618`** (`v0.4`: `0.615 / 0.616`) vs Official `Rhubarb v1.14.0` (`-r phonetic`): `0.432` (**`+18.7 / +18.6 pts`**)
- **Bilabial `A` (`p/b/m`) F1:** **`0.576 / 0.565`** vs Rhubarb `0.323`
- **Labiodental `G` (`f/v`) F1:** **`0.596 / 0.607`** vs Rhubarb `0.583`
- **Lateral `H` (`l`) F1:** **`0.578 / 0.588`** vs Rhubarb `0.283`
- **Boundary onset MAE:** **`18.76 ms / 25.31 ms`** vs Rhubarb `44.55 ms`
- **Silence jaw-flap FP:** **`5.75% / 6.58%`** vs Rhubarb `32.53%`
- **High-pitch `+4` semitones Macro-F1 (raw / Viterbi):** **`0.521 / 0.522`** (`-15.89% / -15.50%` rel. drop; Female **`0.493` raw**) vs `v0.4` `0.496` (Female `0.466` raw) and Rhubarb `0.344` (Female `0.277`)
- **Direct 6-class anime (`v15 → N, a, i, u, e, o`, first-90 unique TIMIT speakers):** **`0.714`** (`0 st`, `94.6%` closure) / **`0.625`** (`+4 st`, `93.3%` closure) vs `pyoko` `0.663` (`82.3%` closure) / `0.605` (`79.0%` closure).

### 3. Speaker-disjoint 7-language official speech test (`3,600` utterances)

- **9-Rhubarb Macro-F1:** **`0.731`** (Weighted-F1 **`0.856`**, `-0.005` vs `v0.4`'s `0.736`) vs uLipSync-style MFCC baseline `0.271`
- **15-Oculus Macro-F1:** **`0.713`** (Weighted-F1 **`0.826`**)
- **Bilabial `A` / Labiodental `G` / Lateral `H` F1:** **`0.728 / 0.648 / 0.680`**
- **Boundary onset MAE:** **`11.66 ms`**
- **High-pitch (`+4` semitones) relative drop:** **`4.54%`**
- **Dedicated room-noise / silence FP:** **`0.00%`**
- **Per-language Macro-F1:** `es=0.791`, `en=0.747`, `fr=0.702`, `de=0.683`, `zh=0.672`, `ko=0.668`, `ja=0.601`

### 4. Quantization parity (`Q4_g64` vs `Q8_g64` vs `FP16`)

Evaluated with `NumpyLipSyncModel` on the matched first-90 unique TIMIT split and `lem-singing-corpus` validation (pointwise `pw1`/`pw2` matrices use symmetric group-64 scales while stem, depthwise convolutions, norms, and heads stay FP16):
- **`Q4_g64` (`1.85 MiB` `.ls2d`):** TIMIT `0 st` R9 Viterbi **`0.6207`** (`+0.0058` vs NumPy FP16 `0.6149`), TIMIT `+4 st` R9 Viterbi **`0.5232`** (`-0.0048` vs `0.5280`), TIMIT `0 st` direct anime-6 **`0.7144`** (`+0.0004` vs `0.7140`), `lem-singing-corpus` val **`0.9327`** (`+0.0111` vs `0.9216`).
- **`Q8_g64` (`3.43 MiB` `.ls2d`):** stays within `±0.0015` of FP16 across every benchmark.

## Provided weight files

- `lipsync_student_q4.ls2d` (`1.85 MiB`, recommended for Browser Studio and `lipsync-2d-web` `27 KB` SIMD128 WASM)
- `lipsync_student_q8.ls2d` (`3.43 MiB`) and `lipsync_student_fp16.ls2d` (`6.50 MiB`)
- `lipsync_student_q4.npz` (`1.88 MiB`, bundled inside `<2 MB` Blender and Krita plugins) and `lipsync_student_fp16.npz` (`6.52 MiB`)
- `onnx/lipsync_student_offline_fp16.onnx` (`6.55 MiB`) & `onnx/lipsync_student_streaming_fp16.onnx` (`6.54 MiB`)
- `onnx/lipsync_student_offline_int8.onnx` (`3.57 MiB`) & `onnx/lipsync_student_streaming_int8.onnx` (`3.55 MiB`)
- `onnx/lipsync_student_offline_fp32.onnx` (`13.05 MiB`) & `onnx/lipsync_student_streaming_fp32.onnx` (`13.03 MiB`)
- `config.json` (model metadata, viseme vocabularies, and frontend constants)

## Limitations and intended use

`lipsync-2d` targets solo and indie 2D animation, Vocaloid and anime MV production, Live2D rigs, Blender Grease Pencil, Krita, After Effects, OpenToonz/Tahoma2D, AviUtl, Spine, Unity, Godot, and client-side browser lip-sync. The 3,600-utterance multilingual test scores use `wav2vec2-xlsr-53-espeak-cv-ft` IPA alignments and are paired with zero-shot human hand-annotated TIMIT, UTAU singing, and VocalSet evaluations. Spoken Japanese (`0.601`) remains lower than Spanish and English, and pitched bowed strings overlapping 250–3600 Hz formants or overlapping multi-speaker recordings still blur cue boundaries.
