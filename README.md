# lipsync-2d

Real-time 2D lip-sync for seven languages and Vocaloid or anime singing, packed into a `1.93 MiB` quantized model (`Q4_g64` + `78 KiB` causal `VocalGate v4e` BGM gate; `6.55 MiB` FP16 ONNX, Apache-2.0). It runs inside a `35.3 KiB` (`36.2 KB`) browser WebAssembly SIMD128 kernel at under half a millisecond per frame, ships as self-contained `<2 MB` offline plugins for Blender and Krita, and bridges OpenUtau, SynthV 2, UTAU, and VOCALOID scores and authored performance curves straight into Live2D, Blender 5.2, AviUtl2, and twelve 2D animation formats.

**Try it:** [HF Space](https://huggingface.co/spaces/Lumonopolis/lipsync-2d-studio) · [Browser Studio](https://lumonopolis.github.io/lipsync-2d/) · [Watch Film (23.0 s, Real Blender 5.2.1 2D Animation + .ustx)](https://lumonopolis.github.io/lipsync-2d/showcase/) · [Weights](https://huggingface.co/Lumonopolis/lipsync-2d)

<p align="center">
  <a href="https://lumonopolis.github.io/lipsync-2d/showcase/">
    <img src="docs/assets/lipsync-2d-showcase.webp" alt="blender-lipsync-2d v0.5.0 inside Blender 5.2.1 2D Animation — baking Q4_g64 Japanese anime singing audio and an OpenUtau .ustx vocal score directly onto Grease Pencil v3 mouth keyframes — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/lipsync-2d/showcase/">click to watch the full 23.0 s real Blender 5.2.1 film with Japanese and English singing audio</a> · <a href="https://lumonopolis.github.io/lipsync-2d/">Open Studio</a></em>
</p>

## Why use it

Speech-only lip-sync tools tend to snap the mouth shut halfway through a held sung note, and most plugins make you juggle Python wheels, system binaries, or external CLI installs. `lipsync-2d v0.5` keeps everything self-contained and handles both spoken dialogue and sustained singing.

- **Singing and 7-language dialogue out of the box.** The `v0.5` model handles English, Spanish, French, German, Mandarin, Korean, and Japanese speech alongside sustained vocal lines without a phoneme dictionary or per-voice calibration. With shipped `Q4_g64 + VocalGate v4e` (`--denoise auto`), key-disjoint `lem-singing-corpus` (`200` takes) hits **`0.926` direct anime-6 F1 (`95.6%` open)** and unseen 4-singer `VocalSet 1.1` (`635` clips) hits **`0.872` Rhubarb-9 / `0.873` anime-6 F1 (`96.5%` open, up from `43.4%` in `v0.4`)**, while zero-shot human-annotated TIMIT speech also improves on both normal and `+4` semitone high-pitched voices.
- **Direct vocal-synth score & SynthV 2 / OpenUtau performance-curve bridge.** Load an OpenUtau (`.ustx`), Synthesizer V 1/2 (`.svp`), UTAU (`.ust`), VOCALOID (`.vsqx`), or `.lab` project straight into the CLI, Browser Studio, Blender extension, or Krita docker with zero audio inference. Use `lipsync-2d perf` to translate full authored SynthV 2 (`mouthOpening`, `loudness`, `tension`, `breathiness`, `pitchDelta`, `voicing`, `vibratoEnv`) and OpenUtau (`pitd`, `dyn`, `bre`/`brec`, `tenc`/`tens`, `voic`, `ene`) expression lanes directly into monotone-cubic Live2D `.motion3.json`, Blender 4.4+/5.2 Slotted-Action F-Curve `.py`, and UTF-8 AviUtl2 `.object` files (mouth, anticipatory breath, anti-vibrato head pitch/tilt, brow, and rest-aligned blinks).
- **Tiny `<2 MB` offline plugins for Blender and Krita.** Both `blender-lipsync-2d` (`1.87 MB`, Blender 4.3–5.2+, GPL-3.0-or-later) and `krita-lipsync-2d` (`1.91 MB`, Krita 5.x, with macOS/Linux/Windows C11 libraries bundled in GitHub Releases) pack quantized `Q4_g64 + VocalGate v4e` weights and native Japanese kuchipaku openness modes (`閉/小/中/大` and `閉/半開/開`) so you don't need `pip`, `onnxruntime`, `eSpeak`, or an internet connection.
- **Fast browser light table and `35.3 KiB` WASM-SIMD engine.** The Browser Studio loads a `35.3 KiB` (`36,155 B`) SIMD128 WebAssembly kernel and `1.93 MiB` `.ls2d` weights (`0.38–0.47 ms` per 20 ms frame on desktop and mobile, `42–53×` real-time) with an automatic `onnxruntime-web` fallback. You can switch between `9-RHUBARB` shapes, Japanese 5-vowel anime cards (`ん あ い う え お`) decoded straight from the 15-viseme head, and Japanese kuchipaku openness charts.
- **Twelve production exports and OpenToonz drop-in CLI.** Export Rhubarb JSON/TSV/XML, Live2D Cubism `.motion3.json` (with optional `ParamA`–`ParamO` vowel curves), AviUtl / PSDToolKit `.lab`, AviUtl2 `.object`, After Effects `.jsx`, Moho / OpenToonz `.dat` (Rhubarb or Preston Blair), Spine 4.2 JSON, Unity `.anim`, Godot 4 `.tres`, Blender 5 `.py`, and transparent RGBA PNG `.zip`. Passing Rhubarb-style flags (`-r phonetic`, `--extendedShapes`, `--machineReadable`) works as a drop-in replacement inside OpenToonz and Tahoma2D.
- **Causal `VocalGate v4e` BGM suppression.** Bundled `.npz` and `.ls2d` archives embed a `~78 KiB` causal `VocalGate v4e` (`Q8_g64`) active under `--denoise auto` and `on` — cutting pure-BGM jaw-flap to `2.50%` (`Hard104`) / `3.37%` (`Canon104`) / `0.00%` (`Legacy3`) while keeping `96.5%` open recall on unseen human singing and `0.633` R9 Macro-F1 on clean TIMIT speech.

## Working on a take

**Load audio / score** opens local audio (WAV, MP3, OGG, FLAC) or a vocal-synth score (`.ustx`, `.svp`, `.ust`, `.vsqx`, `.lab`), or you can click `EN`, `JA`, `ES`, `SING`, or `SWEEP` to try a built-in clip. Flip **Mouth** between `9-RHUBARB` and `あいうえお` to work with western nine-shape charts or six-card anime vowels. Choose `OTTO` or `MIRA` under **Rig** for a pencil preview, or select `YOURS` to load your own character base and a 3×3 or 9×1 mouth strip in `X, A–H` order.

With the exposure sheet focused, use `←` and `→` to step frames, `↑` and `↓` to pick a cue, and `Shift` with `↑` or `↓` to nudge its start. Press `S` to split, `M` to merge, `Cmd/Ctrl+Z` to undo, and `Esc` to clear the selection. Drag the end of a hold to adjust timing, or drag in `FR` or `DIAL` to scrub.

Click any format under **Deliver** to download it immediately. `PNG SEQ · ZIP` renders transparent frames from your custom rig, while `OTTO` and `MIRA` keep exporting the classic `v0.2` vector artwork for backward compatibility.

## Plugins for Blender and Krita

Grab the self-contained `<2 MB` ZIPs from [GitHub Releases](https://github.com/Lumonopolis/lipsync-2d/releases), or build them locally with `python scripts/build_plugins.py` (`--quant q4` builds the `1.8 MB` ZIP by default; `--quant q8` and `--quant fp16` are also supported).

- **Blender 4.3–5.2+ (`plugins/blender-lipsync-2d`):** Open **Edit → Preferences → Get Extensions → ▾ → Install from Disk...** and pick the ZIP. Open the **LipSync** tab in the 3D Viewport or Video Sequencer sidebar (`N`), choose a **VSE Strip**, **Audio File**, or **Vocal Score**, and click **Bake Lip-Sync**. It keyframes Grease Pencil v3/v2 `Time Offset` (`Fixed Frame` plus optional layer filter), Mesh Shape Keys (`viseme_X`–`H` plus optional curves), or 2D properties and Pose Bones.
- **Krita 5.x (`plugins/krita-lipsync-2d`):** Open **Tools → Scripts → Import Python Plugin from File...**, restart Krita, and enable **Settings → Dockers → LipSync 2D**. Point it at your `X, A–H` (or Preston Blair) mouth group and either Krita's timeline audio, a local audio file, or a vocal-synth score, then click **Generate** to write stepped keyframes onto `Mouth (LipSync)`.

## Quickstart

```bash
pip install "lipsync-2d[onnx]"

# Export audio to After Effects, Live2D Cubism .motion3.json, or AviUtl .lab
lipsync-2d voice.wav -f ae -o voice_ae.jsx
lipsync-2d chorus.wav -f motion3 --live2d-vowels -o chorus.motion3.json
lipsync-2d chorus.wav -f lab -o chorus.lab

# Convert an OpenUtau or SynthV vocal score directly (no audio needed)
lipsync-2d track.ustx -f motion3 -o track.motion3.json

# Translate full SynthV 2 (.svp) or OpenUtau (.ustx) performance lanes into Live2D / Blender 5.2 / AviUtl2
lipsync-2d perf song.svp -f motion3 -o song.motion3.json
lipsync-2d perf song.ustx -f blender -o song_fcurves.py
lipsync-2d perf song.svp -f aviutl2 -o song.object

# Batch a whole dialogue folder in one session
lipsync-2d batch ./dialogue/ -o ./out/ -f all --fps 24
```

If you want pure-NumPy inference without `onnxruntime` (`pip install lipsync-2d`), pass `-m path/to/lipsync_student_q4.npz` (or extract `weights/lipsync_student_q4.npz` from either plugin ZIP).

```ts
// npm install lipsync-2d-web
import { LipSyncEngine, toLive2DMotion3Json, toPsdToolkitLab } from "lipsync-2d-web";

const engine = new LipSyncEngine({ simdWasmUrl: "/wasm/lipsync2d_simd.wasm" });
await engine.loadSimdModel(
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/lipsync_student_q4.ls2d",
);

const result = await engine.analyzeAudio(audioBuffer, audioBuffer.sampleRate, { denoise: "auto" });
const motion3 = toLive2DMotion3Json(result.frames, result.rhubarbCues, 30, true, true);
const aviutlLab = toPsdToolkitLab(result.rhubarbCues, true);
```

## How it scores

On zero-shot human-annotated TIMIT speech (90 balanced 45M/45F speakers, zero training or teacher overlap), `lipsync-2d v0.5` beats official `Rhubarb v1.14.0` on every speech shape, including labiodental `G` (`f/v`), and cuts the high-pitch `+4` semitone drop to `15.9%` raw / `15.5%` Viterbi. On singing (`lem-singing-corpus` validation and unseen `VocalSet` singers), direct 6-class anime vowel decoding reaches `0.922` (`0.933` `Q4_g64`) and `R9→anime6` reaches `0.901` Macro-F1 respectively.

| Benchmark | `lipsync-2d v0.5` | Strongest comparable | Delta |
| --- | ---: | ---: | ---: |
| TIMIT 9-Rhubarb Macro-F1 (90 spk, raw / Viterbi) ↑ | **0.619 / 0.618** | 0.432 (`Rhubarb v1.14.0`) | **+18.7 / +18.6 pts** |
| TIMIT Bilabial `A` (`p, b, m`) F1 ↑ | **0.576** | 0.323 (`Rhubarb v1.14.0`) | **+25.3 pts** |
| TIMIT `+4 st` High-Pitch Female Macro-F1 (raw) ↑ | **0.493** | 0.277 (`Rhubarb v1.14.0`) | **+21.5 pts (1.78×)** |
| TIMIT Direct 6-Class Anime Macro-F1 (`0 st`) ↑ | **0.714** | 0.663 (`pyoko TonePrism v1`) | **+5.2 pts** |
| Singing `lem-singing-corpus` Test (200 takes, shipped Q4+VG `auto`) ↑ | **0.926** A6 (`95.6%` open) | 0.542 (`pyoko TonePrism v1`) | **+38.4 pts** |
| Singing `VocalSet 1.1` Unseen 4 Singers (635 clips, shipped Q4+VG `auto`) ↑ | **0.872** R9 / **0.873** A6 (`96.5%` open) | 0.436 A6 (`pyoko`) / 0.149 R9 (`Rhubarb`) | **+43.7 / +72.3 pts** |

Full singing tables, head-to-head comparisons against `pyoko v0.6.0` and `Rhubarb v1.14.0`, 7-language scores (3,600 utterances), `Q4_g64`/`Q8_g64`/`FP16` quantization deltas, noisy/BGM benchmarks, latency, and headless DCC checks live in [BENCHMARKS.md](BENCHMARKS.md) and [MODEL_CARD.md](MODEL_CARD.md). If you only want ultra-low-latency (`10 ms` lookahead) live streaming of continuous Live2D/VRM curves in Rust, C, or a Web `AudioWorklet` on spoken ZH/JA/EN audio, [`tsubaki39/pyoko`](https://github.com/tsubaki39/pyoko) is lighter and built specifically for that loop; reach for `lipsync-2d` when you need singing, full 9-shape/15-viseme consonants, vocal-synth score bridges, or Blender/Krita/12-format animation exports.

## Limitations and license

Japanese spoken dialogue (`0.601` F1 on the 7-language XLSR-aligned test split) still trails Spanish (`0.791`) and English (`0.747`), though Japanese singing climbs to `0.980` (`val`, `0.985` `Q4_g64`) and `0.892` (200-take key-disjoint test). Adaptive `--denoise` handles stationary noise, HVAC, percussion, and flute or sub-bass beds cleanly, but pitched instruments sitting right over 250–3600 Hz speech formants (like solo bowed strings) or overlapping speakers still blur cue edges.

The core library, weights, TypeScript package, and Browser Studio are licensed under Apache-2.0 ([LICENSE](LICENSE)). The Blender extension (`plugins/blender-lipsync-2d`) is licensed under GPL-3.0-or-later ([plugins/blender-lipsync-2d/LICENSE](plugins/blender-lipsync-2d/LICENSE)) for Blender Extensions compatibility.

Built-in demo clips: English speech comes from LibriSpeech `dev-clean` (`1272-135031-0006`, Panayotov et al. 2015 / OpenSLR 12, CC-BY-4.0); the Japanese anime singing chorus (`sing_demo.wav`) and showcase vocals were rendered from original OpenUtau `.ustx` projects using **CHiAKi (DiffSinger)** (Vocal: CHiAKi (DiffSinger), commercial-use permitted with attribution); the sample OpenUtau scores (`anime_hook_en.ustx`, `sakura_demo.ustx`) and Japanese, Spanish, and phoneme sweep clips are Apache-2.0. The Studio ships [League Gothic, Courier Prime, and Kalam](web/public/fonts/) under the SIL Open Font License 1.1.
