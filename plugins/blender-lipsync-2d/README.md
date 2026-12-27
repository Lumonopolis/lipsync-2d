# LipSync 2D for Blender (4.3–5.2+)

Offline 7-language lip-sync running directly on Blender's bundled Python + NumPy (zero `pip`, zero external binaries, zero network downloads).

## Install
1. Download `blender-lipsync-2d-v0.4.0.zip` from [GitHub Releases](https://github.com/Lumonopolis/lipsync-2d/releases).
2. In Blender: **Edit → Preferences → Get Extensions → ▾ → Install from Disk...** and select the ZIP.

## Use
1. Select your target object:
   - **Grease Pencil (GPv3/GPv2):** draw mouth poses `X, A–H` on frames `1–9` (customizable under **Mouth Frames**). Optional **Layer** filters the Time Offset modifier to your mouth layer only.
   - **Mesh Shape Keys:** name keys `viseme_X`–`viseme_H` (or `mouth_X`–`mouth_H`, optional Oculus `sil`–`ou` / `jaw_open`, `lip_round`, `lip_close`).
   - **2D Property / Rig Bone:** keyframes `rhubarb_viseme` (`0–8`, stepped) on the active object or active Pose Bone.
2. Open the **LipSync** tab in the 3D Viewport or Video Sequencer sidebar (`N`), choose a **VSE Strip** or **Audio File**, and click **Bake Lip-Sync**.
