# LipSync 2D for Krita (5.x)

Offline 7-language lip-sync Docker for Krita 5.x (zero `pip`, zero `numpy`, zero external CLI, zero network downloads).

## Install
1. Download `krita-lipsync-2d-v0.4.0.zip` from [GitHub Releases](https://github.com/Lumonopolis/lipsync-2d/releases).
2. In Krita: **Tools → Scripts → Import Python Plugin from File...** and select the ZIP (or unzip into `pykrita/`).
3. Restart Krita and enable **Settings → Dockers → LipSync 2D**.

## Use
1. Create a Group Layer (e.g. `Mouths`) containing your mouth paint layers named `X, A, B, C, D, E, F, G, H` (or Preston Blair `rest, MBP, etc, E, AI, O, U, FV, L`, or a 9-frame animated reference layer on frames `0–8`).
2. Attach dialogue to Krita's timeline (auto-detected on Krita 5.3+) or choose a WAV/MP3/OGG file in the **LipSync 2D** docker.
3. Click **Generate**. Stepped mouth keyframes are written onto **`Mouth (LipSync)`** at your document's frame rate.
