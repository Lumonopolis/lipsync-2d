# LipSync 2D for Krita (5.x)

Offline 7-language speech and Vocaloid or anime singing lip-sync Docker for Krita 5.x. Official GitHub Release ZIPs (`~1.8 MB`) bundle quantized `v0.5` weights (`weights/lipsync_student_q4.npz`) alongside precompiled C11 libraries for macOS, Linux, and Windows, so it runs straight inside Krita's built-in Python without `pip`, `numpy`, external CLIs, or network downloads (local builds via `scripts/build_plugins.py` compile the C11 library for your host OS).

## Install

1. Download `krita-lipsync-2d-v0.5.0.zip` from [GitHub Releases](https://github.com/Lumonopolis/lipsync-2d/releases).
2. In Krita, open **Tools → Scripts → Import Python Plugin from File...** and select the ZIP (or extract it into your `pykrita/` folder).
3. Restart Krita and enable **Settings → Dockers → LipSync 2D**.

## Use

1. Prepare your mouth artwork as either a Group Layer (for example `Mouths`) containing paint layers named `X, A–H` (or Preston Blair `rest, MBP, etc, E, AI, O, U, FV, L`), or a 9-frame animated reference layer on frames `0–8`.
2. Attach audio to Krita's timeline (auto-detected on Krita 5.3+) or pick a WAV/MP3/OGG audio file or vocal-synth score (`.ustx`, `.svp`, `.ust`, `.vsqx`, `.lab`) in the **LipSync 2D** docker.
3. Click **Generate**. Stepped mouth keyframes land on **`Mouth (LipSync)`** at your document's frame rate.
