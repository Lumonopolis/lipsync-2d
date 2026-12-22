# lipsync-2d

Real-time 2D lip-sync across 7 languages in a 6.55 MB Apache-2.0 ONNX model. Streams in browser WASM (~1.5 ms/frame) and exports Rhubarb, Live2D, Godot 4, and Blender 5 keyframes.

**Try it:** [HF Space](https://huggingface.co/spaces/Lumonopolis/lipsync-2d-studio) · [GitHub Pages](https://lumonopolis.github.io/lipsync-2d/) · [Weights](https://huggingface.co/Lumonopolis/lipsync-2d)

<p align="center">
  <img src="docs/assets/demo-studio.gif" alt="lipsync-2d Browser Studio animating a 2D rig on Japanese speech with waveform and Rhubarb cues" width="100%" />
</p>

## Why use it

- **Multilingual & streaming:** Unlike Rhubarb (English-only, offline phoneme dictionary, `32.5%` silence FP), handles 7 languages (`en, es, fr, de, zh, ko, ja`) out of the box and streams live (`40 ms` lookahead, 11–16× real-time in browser WASM).
- **No per-voice calibration:** Unlike MFCC/uLipSync trackers, tracks bilabials (`p/b/m`) and high-pitched female voices (`+18.9 pts` over Rhubarb at `+4st`) with `0.00%` jaw-flap on dedicated room-noise (`5.7%` vs `32.5%` on TIMIT inter-word silence).
- **Compact & fast:** 6.55 MB FP16 (3.57 MB INT8) causal ConvNeXt-TCN (`0.12 ms`/frame offline CPU, ~1.5 ms/frame WASM streaming).
- **Drop-in exports:** Rhubarb JSON/TSV/XML, 15 Oculus visemes, Live2D JSON, Godot 4 `.tres`, Blender 5 `.py`. Apache-2.0 trained solely on CC0-1.0 / CC-BY-4.0 speech.

## Quickstart

```bash
pip install "lipsync-2d[onnx]"
lipsync-2d voice.wav -f json -o cues.json   # or tsv, xml, live2d, godot, blender
```

```ts
// npm install lipsync-2d-web (serve onnxruntime-web/dist WASM files at /ort/)
import { LipSyncEngine, toRhubarbJson } from "lipsync-2d-web";
const HF = "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx";
const engine = new LipSyncEngine({ wasmPaths: "/ort/" });
await engine.loadModel(`${HF}/lipsync_student_offline_fp16.onnx`, `${HF}/lipsync_student_streaming_fp16.onnx`);
const json = toRhubarbJson((await engine.analyzeAudio(audioBuffer)).rhubarbCues, audioBuffer.duration, "voice.wav");
```

## Accuracy vs Rhubarb v1.14.0 (TIMIT, 90 speakers)

| Metric | `lipsync-2d` | `Rhubarb v1.14.0` | Delta |
| --- | ---: | ---: | ---: |
| 9-Rhubarb Macro-F1 ↑ | **0.616** | 0.432 | **+18.4 pts** |
| Bilabial `A` (`p, b, m`) F1 ↑ | **0.555** | 0.323 | **+23.2 pts** |
| Boundary Onset MAE ↓ | **25.2 ms** | 44.6 ms | **-43.4%** |
| Silence Jaw-Flap FP ↓ | **5.7%** | 32.5% | **-82.5%** |
| High-Pitch `+4st` Female F1 ↑ | **0.466** | 0.277 | **+18.9 pts** |

Full 7-language scores (3,600 utterances), latency, parity, and DCC verification: [BENCHMARKS.md](BENCHMARKS.md) · [MODEL_CARD.md](MODEL_CARD.md).

## Limits and license

On the 7-language test set, Japanese (`0.611` F1) trails Spanish (`0.791`) and English (`0.756`); on TIMIT, Rhubarb edges ahead on labiodental `G` (`f/v`: `0.583` vs `0.568`). Built for clean dialogue; background music or overlapping speakers degrade boundaries.

Apache-2.0 — [LICENSE](LICENSE).
