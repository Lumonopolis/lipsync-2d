# LipSync 2D for Blender (4.3–5.2+)

Offline 7-language speech and Vocaloid or anime singing lip-sync inside Blender's bundled Python and NumPy. The self-contained `1.79 MB` ZIP includes quantized `v0.5` weights (`weights/lipsync_student_q4.npz`), so you don't need `pip`, external CLI tools, or an internet connection.

## Install

1. Download `blender-lipsync-2d-v0.5.0.zip` from [GitHub Releases](https://github.com/Lumonopolis/lipsync-2d/releases).
2. In Blender, open **Edit → Preferences → Get Extensions → ▾ → Install from Disk...** and select the ZIP.

## Use

1. Select the object you want to animate:
   - **Grease Pencil (GPv3 or GPv2):** draw mouth poses `X, A–H` on frames `1–9` (or set custom frame numbers under **Mouth Frames**). Set **Layer** if you want the Time Offset modifier limited to your mouth layer.
   - **Mesh Shape Keys:** name your keys `viseme_X` through `viseme_H` (or `mouth_X`–`mouth_H`, plus optional Oculus `sil`–`ou` and `jaw_open`, `lip_round`, `lip_close`).
   - **2D Property or Rig Bone:** select any object or Pose Bone to receive stepped `rhubarb_viseme` (`0–8`) keyframes.
2. Open the **LipSync** tab in the 3D Viewport or Video Sequencer sidebar (`N`).
3. Pick a **VSE Strip**, an **Audio File** (WAV/MP3/OGG/FLAC), or a **Vocal Score** (`.ustx` OpenUtau, `.svp` SynthV, `.ust` UTAU, `.vsqx` VOCALOID, or `.lab`), then click **Bake Lip-Sync**.

Licensed under GPL-3.0-or-later ([LICENSE](LICENSE)).
