# lipsync-2d

Real-time 2D lip-sync across 7 languages in a 6.55 MiB Apache-2.0 model — with native **Blender 4.3–5.2+ Extension** and **Krita 5.x Docker** (`<7 MB` offline ZIPs, zero `pip` or external binaries), an interactive Browser Studio, custom character / 9-mouth sprite-sheet preview, adaptive noisy/BGM suppression, batch CLI, and 11 production DCC exporters.

**Try it:** [HF Space](https://huggingface.co/spaces/Lumonopolis/lipsync-2d-studio) · [Browser Studio](https://lumonopolis.github.io/lipsync-2d/) · [Watch Film (28.6 s, EN/JA/ES audio)](https://lumonopolis.github.io/lipsync-2d/showcase/) · [Weights](https://huggingface.co/Lumonopolis/lipsync-2d)

<p align="center">
  <a href="https://lumonopolis.github.io/lipsync-2d/showcase/">
    <img src="docs/assets/lipsync-2d-showcase.webp" alt="lipsync-2d Browser Studio — animated preview of the night light table, exposure sheet editing, custom character rig, and After Effects export — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/lipsync-2d/showcase/">click to watch the full 28.6 s film with EN/JA/ES audio</a> · <a href="https://lumonopolis.github.io/lipsync-2d/">Open Studio</a></em>
</p>

## Why use it

- **Native Blender 4.3–5.2+ & Krita 5.x plugins (`<7 MB` offline ZIPs):** Pure-NumPy / zero-dep C11 `CausalConvNeXt` inference (`<1e-5` parity vs ONNX; 10 s CPU audio in `~0.14 s` pure NumPy, `~0.05 s` macOS Accelerate C11, `~0.30 s` portable C11) with bundled FP16 weights — zero `pip`, zero `onnxruntime`/`vosk`/`eSpeak` wheels, and zero network downloads.
  - **Blender (`blender-lipsync-2d`):** Reads Video Sequencer sound strips or local WAV/MP3/OGG/FLAC files and bakes stepped `CONSTANT` keyframes onto Grease Pencil v3/v2 `Time Offset` (`Fixed Frame` + layer filter), Mesh Shape Keys (`viseme_X`–`H` + optional curves/Oculus), or 2D properties / Pose Bones (Blender 5 Slotted Actions + legacy).
  - **Krita (`krita-lipsync-2d`):** Auto-detects timeline audio (`doc.audioTracks()` / `.kra`) or local audio, reads a 9-mouth library group (`X, A–H` or Preston Blair `rest, MBP, etc, E, AI, O, U, FV, L`) or 9-frame animated reference layer, and writes stepped keyframes onto `Mouth (LipSync)`.
- **Multilingual & real-time:** Handles 7 languages (`en, es, fr, de, zh, ko, ja`) out of the box with no phoneme dictionary or per-voice calibration, streaming at ~1.5 ms/frame (`11–16×` real-time) in browser WASM (`40 ms` lookahead).
- **Browser Studio** turns dialogue into a five-second exposure sheet at 12, 24 or 30 fps. Select a letter, then pick a mouth card or press its letter. Drag the end of a hold to change timing. Drag in FR or DIAL to scrub. On a phone, use the cue and START tabs below the sheet.
- **11 production exports + batch CLI:** Rhubarb JSON/TSV/XML, After Effects `.jsx`, Moho / OpenToonz `.dat` (Rhubarb or Preston Blair), Spine 4.2 JSON, Unity `.anim`, Godot 4 `.tres`, Blender 5 `.py`, Live2D JSON, and transparent RGBA PNG `.zip`, plus `lipsync-2d batch` for full dialogue folders.
- **Noisy/BGM resilience (`--denoise auto|on|off`):** Adaptive speech-band HPF + Mel-Wiener suppressor cuts stationary noise and BGM jaw-flapping without touching clean studio dialogue in `auto` mode (`0.000` F1 drop on clean TIMIT, `<1e-5` Python↔TS parity; explicit `on` mode adds stronger BGM gating with a minor `-1.5 pts` clean trade-off).

## Editing a take

**Load track** accepts local audio. Choose OTTO or MIRA for a pencil preview. For your own artwork, select YOURS, load the character base, then add individual sprites or a 3×3 or 9×1 sheet in X, A–H order. Drag the cross to place the mouth and its corner handle to resize it. Hide the guide to check playback.

With the exposure sheet focused, use ← and → to step frames, ↑ and ↓ to select a cue, and Shift with ↑ or ↓ to nudge its start. Press S to split, M to merge, Cmd/Ctrl+Z to undo and Esc to clear the selection.

Choose a format under **Deliver** to download it. PNG SEQ · ZIP renders transparent frames from your custom rig. The two built-in previews export the original v0.2 vector artwork for compatibility.

## Native plugins (Blender 4.3–5.2+ & Krita 5.x)

Download the self-contained `<7 MB` ZIPs from [GitHub Releases](https://github.com/Lumonopolis/lipsync-2d/releases) (or build locally with `python scripts/build_plugins.py`, which requires `numpy`, `onnx`, and `huggingface_hub` unless `--weights path/to/model.npz` is passed):

- **Blender 4.3–5.2+ (`plugins/blender-lipsync-2d`):** **Edit → Preferences → Get Extensions → ▾ → Install from Disk...** → open the **LipSync** tab (`N` sidebar in 3D Viewport or Video Sequencer) → pick a **VSE Strip** or **Audio File** → **Bake Lip-Sync**.
- **Krita 5.x (`plugins/krita-lipsync-2d`):** **Tools → Scripts → Import Python Plugin from File...** → restart Krita → **Settings → Dockers → LipSync 2D** → choose your `X, A–H` mouth group and audio → **Generate**.

## Quickstart

```bash
pip install "lipsync-2d[onnx]"
lipsync-2d voice.wav -f ae -o voice_ae.jsx             # json, tsv, xml, dat, ae, spine, unity, live2d, godot, blender
lipsync-2d batch ./dialogue/ -o ./out/ -f all --fps 24 # single session across full dialogue folder
```

For pure-NumPy inference without `onnxruntime` (`pip install lipsync-2d`), pass `-m path/to/lipsync_student_fp16.npz` using `weights/lipsync_student_fp16.npz` from either plugin ZIP (or exported via `lipsync_2d.export_npz_weights`).

```ts
// npm install lipsync-2d-web (serve onnxruntime-web/dist WASM files at /ort/)
import { LipSyncEngine, toAfterEffectsJsx, toSpineJson } from "lipsync-2d-web";
const HF = "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx";
const engine = new LipSyncEngine({ wasmPaths: "/ort/" });
await engine.loadModel(`${HF}/lipsync_student_offline_fp16.onnx`, `${HF}/lipsync_student_streaming_fp16.onnx`);
const { rhubarbCues } = await engine.analyzeAudio(audioBuffer, audioBuffer.sampleRate, { denoise: "auto" });
const aeScript = toAfterEffectsJsx(rhubarbCues, 24);
const spineJson = toSpineJson(rhubarbCues, "dialogue");
```

## Accuracy vs Rhubarb v1.14.0 (TIMIT, 90 speakers)

| Metric | `lipsync-2d` | `Rhubarb v1.14.0` | Delta |
| --- | ---: | ---: | ---: |
| 9-Rhubarb Macro-F1 ↑ | **0.616** | 0.432 | **+18.4 pts** |
| Bilabial `A` (`p, b, m`) F1 ↑ | **0.555** | 0.323 | **+23.2 pts** |
| Boundary Onset MAE ↓ | **25.2 ms** | 44.6 ms | **-43.4%** |
| Silence Jaw-Flap FP ↓ | **5.7%** | 32.5% | **-82.5%** |
| High-Pitch `+4st` Female F1 ↑ | **0.466** | 0.277 | **+18.9 pts** |

Full 7-language scores (3,600 utterances), disjoint noisy/BGM benchmarks, latency, Python↔TS parity, and headless DCC verification: [BENCHMARKS.md](BENCHMARKS.md) · [MODEL_CARD.md](MODEL_CARD.md).

## Limits and license

Japanese (`0.611` F1) trails Spanish (`0.791`) and English (`0.756`) on the 7-language test split; on TIMIT, Rhubarb edges ahead on `G` (`f/v`: `0.583` vs `0.568`). Adaptive `--denoise` suppresses stationary room noise, HVAC, percussion, and flute/sub-bass beds cleanly, but pitched instruments overlapping 250–3600 Hz speech formants (such as solo bowed strings) or overlapping speakers still degrade boundaries.

Apache-2.0 — [LICENSE](LICENSE). Built-in demo clips: English from LibriSpeech `dev-clean` (`1272-135031-0006`, Panayotov et al. 2015 / OpenSLR 12, CC-BY-4.0); Japanese, Spanish, and phoneme sweep clips generated for this repository (Apache-2.0).

The Studio ships [League Gothic, Courier Prime and Kalam](web/public/fonts/) under the SIL Open Font License 1.1.
