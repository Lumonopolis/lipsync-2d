---
license: apache-2.0
pipeline_tag: audio-classification
library_name: onnx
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

Real-time causal streaming 2D lip-sync and viseme prediction model (`3.41M` student + `66.7K` `VocalGate v4e` parameters, `1.93 MiB` `Q4_g64` `.ls2d` / `6.55 MiB` FP16 ONNX, Apache-2.0) built for both 7-language spoken dialogue and sustained Vocaloid or anime singing. It runs inside a `36.2 KB` (`35.3 KiB`) browser WebAssembly SIMD128 kernel (`0.38–0.47 ms`/frame), `<2 MB` offline Blender and Krita plugins, Python CLI/NumPy, and ONNX Runtime.

## Model overview

The main network is a 10-block pure causal ConvNeXt-TCN (`channels=288`, `kernel_size=5`, `dilations=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16)`) with a 5.0-second receptive field, `lookahead_frames=2` (`40 ms` bounded lookahead), and zero recurrent or GRU ops. Bundled `.npz` and `.ls2d` archives also embed `VocalGate v4e`, a 6-block causal ConvNeXt-TCN (`channels=48`, `dilations=(1, 2, 4, 8, 16, 32)`, `~78 KiB` `Q8_g64`) active whenever `--denoise` is `auto` or `on` to suppress instrumental BGM jaw-flap while preserving singing vocals.

Audio enters at 16 kHz mono, passes through speech-gated RMS normalization (`-18 dBFS` target above a `-46 dBFS` gate, `+20 dB` max cap) and an optional adaptive speech-band HPF (`95–170 Hz`) plus dual-floor Mel-Wiener suppressor (`--denoise auto|on|off`), and is converted into an 80-bin causal Slaney Log-Mel spectrogram (`25 ms` periodic Hann window, `10 ms` hop, 512 FFT, `64–7800 Hz`, fixed scaling `(logMel + 6.0) / 4.0`).

At `50 Hz` (`20 ms` per frame), the model outputs three aligned heads:
- `viseme15_logits`: 15 canonical Oculus visemes (`sil, PP, FF, TH, DD, kk, CH, SS, nn, RR, aa, E, ih, oh, ou`), also decoded directly into 6 Japanese/anime vowel shapes (`N/ん, a/あ, i/い, u/う, e/え, o/お`) without consonant-to-vowel collapse.
- `rhubarb9_logits`: 9 Rhubarb mouth shapes (`X, A, B, C, D, E, F, G, H`) with lateral `/l/` mapped directly to `H`.
- `mouth_curves`: 3 continuous sigmoid curves in `[0, 1]` (`jawOpen, lipRound, lipClose`).

## Training data and distillation

`v0.5.0` fine-tunes the `v0.4` CausalConvNeXt backbone on 100% commercially permissive (CC0-1.0 / CC-BY-4.0) speech and singing corpora, using strictly disjoint official splits:

- **7-language speech (`27,427` train / `3,481` val / `3,600` test):** LibriSpeech `train-clean-100` / `dev-clean` / `test-clean` (CC-BY-4.0), Google FLEURS across `en, es, fr, de, zh, ko, ja` (CC-BY-4.0), Mozilla Common Voice 19 `ja, fr, de, es, zh-CN` (CC0-1.0), and Zeroth-Korean (CC-BY-4.0). Teacher alignments come from `facebook/wav2vec2-xlsr-53-espeak-cv-ft` with an audited 392-token IPA mapping, energy-VAD midpoint-span CTC blank expansion, `±4.5` semitone pitch warping, gain/noise/SpecAugment perturbations, and 12% synthetic silence and room-noise negatives.
- **English and Japanese singing (`wik-wav/lem-singing-corpus`, CC-BY-4.0, credit `wik_wav`):** Official UTAU `train` partition held key-disjoint from both the 24-take official `validation` split and a 200-take (`100` EN + `100` JA) key-disjoint test split, mapped directly from ground-truth singing phoneme timestamps (`ph_seq` / `ph_dur`) with sustained vowel-hold augmentation.
- **Human singing techniques (`VocalSet 1.1`, Zenodo `1442513`, CC-BY-4.0):** 14 training singers (`female1–6, male1–8`), 2 validation singers (`female7, male9`), and 4 strictly unseen test singers (`female8, female9, male10, male11`, `635` clips, `225,069` frames) across straight, vibrato, belt, breathy, vocal fry, trill, and scale techniques. Both `LipSyncStudent` and `VocalGate v4e` train only on the 14 training singers; `VocalGate v4e` additionally trains on CC0/CC-BY instrumental BGM and room-impulse pools (`MUSAN`, `FSD50K`, `150` RIRs).

## Evaluation summary

### 1. Shipped singing & BGM benchmarks (`Q4_g64 + VocalGate v4e`, `denoise="auto"` / `"on"`)

> **Train-split vs zero-shot note:** `lipsync-2d` trained on disjoint partitions of `LEM` and `VocalSet` (14 training singers), whereas `Rhubarb v1.14.0` and `tsubaki39/pyoko` (`TonePrism v1`) are evaluated out-of-the-box zero-shot on both singing sets. Only TIMIT (Section 2) is zero-shot for all three systems.

- **`wik-wav/lem-singing-corpus` key-disjoint test (`200` takes: `100` EN + `100` JA, `39,654` frames):**
  - Shipped `Q4+VG v4e` (`auto`): 9-Rhubarb Macro-F1 **`0.8310`**, direct anime-6 **`0.9261`** (`vowel-5 0.9183`), **`95.6%`** open recall (`on`: `R9 0.7257`, `A6 0.8859`, `89.0%` open; raw ungated `FP16`: `R9 0.8490`, `A6 0.9307`, `96.7%` open).
  - Zero-shot rivals: `pyoko` `A6 0.5416 / V5 0.5147` (`94.6%` open); `Rhubarb v1.14.0` `R9 0.2880 / A6 0.3110` (`93.0%` open).
- **`VocalSet 1.1` strictly unseen 4 singers (`635` clips, `225,069` frames):**
  - Clean — shipped `Q4+VG v4e` (`auto`): **`R9 0.8718`**, **`A6 0.8725`** (`vowel-5 0.8826`), **`96.5%`** open (`3.45%` gate false closure; `f8 94.1%`, `f9 97.2%`, `m10 98.1%`, `m11 96.9%`); `on`: `R9 0.8519`, `A6 0.8528`, `95.3%` open; raw ungated `FP16`: `R9 0.8997`, `A6 0.9000`, `99.6%` open.
  - Zero-shot rivals (Clean): `pyoko` `A6 0.2688 / V5 0.2714` (`29.9%` open); `Rhubarb v1.14.0` `R9 0.1949 / A6 0.1869` (`77.7%` open).
  - `+0 dB` held-out polyphonic BGM — shipped `Q4+VG v4e` (`auto`): **`R9 0.3924`**, **`A6 0.3897`** (`vowel-5 0.4014`), **`60.8%`** open (`35.4%` gate false closure; `f8 52.3%`, `f9 44.0%`, `m10 73.0%`, `m11 76.1%`); `on`: `R9 0.3749`, `A6 0.3717`, `59.0%` open.
- **Pure BGM rejection, full songs & `5.5 s` re-entry (`Q4+VG v4e`, `auto` / `on`):**
  - Pure BGM FP: `Hard104 2.50% / 2.40%`, `Canon104 3.37% / 3.30%`, `Val100 2.01% / 1.93%`, `Legacy3 0.00% / 0.00%`.
  - Full songs: `Cortez` intro/vocal `0.0% / 61.4%` (`on 0.0% / 58.2%`), `Rxbyn` `0.0% / 45.0%` (`on 0.0% / 28.1%`), `CHiAKi` `ch1/brk/ch2` `88.3% / 12.3% / 99.3%`.
  - `5.5 s` instrumental-break re-entry (`0 dB`): `Canon104+LEM` `med 40 / p90 140 ms` (`on 40 / 204 ms`), `Hard104+LEM` `med 40 / p90 120 ms`.
  - Cold `Hikari.wav` (`intro/v1/brk/v2`): `auto 55/55, 5/151, 114/116, 19/159` (`on 55/55, 8/151, 114/116, 30/159`); `inst.wav` `0.0%` FP.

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

- `lipsync_student_q4.ls2d` (`1.93 MiB`, includes `~78 KiB` `VocalGate v4e`; recommended for Browser Studio and `lipsync-2d-web` `36.2 KB` SIMD128 WASM)
- `lipsync_student_q8.ls2d` (`3.43 MiB`) and `lipsync_student_fp16.ls2d` (`6.50 MiB`)
- `lipsync_student_q4.npz` (`1.98 MiB`, includes `VocalGate v4e`, bundled inside `<2 MB` Blender and Krita plugins) and `lipsync_student_fp16.npz` (`6.52 MiB`)
- `onnx/lipsync_student_offline_fp16.onnx` (`6.55 MiB`) & `onnx/lipsync_student_streaming_fp16.onnx` (`6.54 MiB`)
- `onnx/lipsync_student_offline_int8.onnx` (`3.57 MiB`) & `onnx/lipsync_student_streaming_int8.onnx` (`3.55 MiB`)
- `onnx/lipsync_student_offline_fp32.onnx` (`13.05 MiB`) & `onnx/lipsync_student_streaming_fp32.onnx` (`13.03 MiB`)
- `config.json` (model metadata, viseme vocabularies, and frontend constants)

## Limitations and intended use

`lipsync-2d` targets solo and indie 2D animation, Vocaloid and anime MV production, Live2D rigs, Blender Grease Pencil, Krita, After Effects, OpenToonz/Tahoma2D, AviUtl, Spine, Unity, Godot, and client-side browser lip-sync. The 3,600-utterance multilingual test scores use `wav2vec2-xlsr-53-espeak-cv-ft` IPA alignments and are paired with zero-shot human hand-annotated TIMIT plus disjoint UTAU singing and unseen-singer VocalSet evaluations. Spoken Japanese (`0.601`) remains lower than Spanish and English. With `VocalGate v4e` enabled (`denoise="auto"|"on"`), `Canon104` pure-BGM FP sits at `3.37%` (up from `2.46%` on `v4d`, offset by `Hard104` dropping `3.38% -> 2.50%`), `CHiAKi` `ch1/brk` shifts to `88.3%/12.3%`, and quiet/breathy female singing buried at `+0 dB` polyphonic BGM remains partially gated (`female9 44.0%`, `breathy 41.2%`); use `--denoise off` for clean unaccompanied takes. Pitched bowed strings or organ overlapping 250–3600 Hz formants and overlapping multi-speaker recordings still blur cue boundaries.
