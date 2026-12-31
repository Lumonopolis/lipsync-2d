"""LipSync 2D — native Blender 4.3-5.2+ extension (zero external deps, pure NumPy)."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from .bake import (
    DEFAULT_ANIME_FRAMES,
    DEFAULT_OPENNESS3_FRAMES,
    DEFAULT_OPENNESS4_FRAMES,
    DEFAULT_SHAPE_FRAMES,
    get_vse_sound_strips,
    run_bake,
)
from .core_bridge import ANIME_VOWELS, OPENNESS3_LEVELS, OPENNESS4_LEVELS, RHUBARB_SHAPES, clear_model_cache


_VSE_ITEMS_CACHE: list[tuple[str, str, str]] = []


def _vse_strip_items(_self, context):
    global _VSE_ITEMS_CACHE
    strips = get_vse_sound_strips(context.scene) if context and context.scene else []
    if not strips:
        _VSE_ITEMS_CACHE = [("__NONE__", "No sound strips", "")]
    else:
        _VSE_ITEMS_CACHE = [(s.name, s.name, "") for s in strips]
    return _VSE_ITEMS_CACHE


_FILE_PATH_OPTS = {"PATH_SUPPORTS_BLEND_RELATIVE"} if getattr(bpy.app, "version", (0, 0, 0)) >= (4, 5, 0) else set()


class LipSync2DProperties(PropertyGroup):
    source: EnumProperty(
        name="Source",
        items=[
            ("VSE", "VSE Strip", "Read audio from a Video Sequencer sound strip"),
            ("FILE", "Audio File", "Read audio directly from disk"),
            ("SCORE", "Vocal Score", "Read .ustx (OpenUtau), .svp (SynthV), .ust, .vsqx, or .lab"),
        ],
        default="VSE",
    )
    vse_strip: EnumProperty(
        name="Strip",
        items=_vse_strip_items,
    )
    audio_file: StringProperty(
        name="File",
        subtype="FILE_PATH",
        default="",
        options=_FILE_PATH_OPTS,
    )
    score_file: StringProperty(
        name="Score",
        description="OpenUtau (.ustx), SynthV (.svp), UTAU (.ust), VOCALOID (.vsqx), or .lab file",
        subtype="FILE_PATH",
        default="",
        options=_FILE_PATH_OPTS,
    )
    score_track: StringProperty(
        name="Track",
        description="Optional vocal track index or name for multi-track scores",
        default="",
    )
    start_frame: IntProperty(
        name="Start",
        default=1,
        min=-1048574,
        max=1048574,
    )
    target: EnumProperty(
        name="Target",
        items=[
            ("AUTO", "Auto", "Grease Pencil Time Offset, Mesh Shape Keys, or Property/Bone"),
            ("GREASE_PENCIL", "Grease Pencil", "Keyframes Time Offset modifier (Fixed Frame)"),
            ("SHAPE_KEYS", "Shape Keys", "Keyframes viseme_X..H and optional continuous curves"),
            ("PROPERTY", "Property / Bone", "Keyframes rhubarb_viseme (0..8) on object or pose bone"),
        ],
        default="AUTO",
    )
    gp_layer: StringProperty(
        name="Layer",
        description="Optional Grease Pencil layer name filter",
        default="",
    )
    mouth_set: EnumProperty(
        name="Mouths",
        items=[
            ("rhubarb", "9-Shape (X, A-H)", "Standard 9-shape Rhubarb viseme chart"),
            ("anime", "Anime (あいうえお)", "6-shape Japanese 5-vowel chart (ん/あ/い/う/え/お)"),
            ("openness4", "Kuchipaku 4 (閉/小/中/大)", "4-level Japanese openness chart (Tsukuyomi-chan / YMM4)"),
            ("openness3", "Kuchipaku 3 (閉/半開/開)", "3-level anime openness chart (閉/半開/開)"),
        ],
        default="rhubarb",
    )
    denoise: EnumProperty(
        name="Denoise",
        items=[
            ("auto", "Auto", "Suppress noisy/BGM tracks without altering clean speech"),
            ("on", "On", "Force speech-band noise and BGM suppression"),
            ("off", "Off", "Disable pre-filtering"),
        ],
        default="auto",
    )
    include_curves: BoolProperty(
        name="Curves",
        description="Also keyframe jaw_open, lip_round, lip_close, and Oculus visemes",
        default=False,
    )
    smooth_shapes: BoolProperty(
        name="Smooth",
        description="Use linear interpolation between Shape Key poses",
        default=False,
    )
    frame_X: IntProperty(name="X", default=DEFAULT_SHAPE_FRAMES["X"], min=0)
    frame_A: IntProperty(name="A", default=DEFAULT_SHAPE_FRAMES["A"], min=0)
    frame_B: IntProperty(name="B", default=DEFAULT_SHAPE_FRAMES["B"], min=0)
    frame_C: IntProperty(name="C", default=DEFAULT_SHAPE_FRAMES["C"], min=0)
    frame_D: IntProperty(name="D", default=DEFAULT_SHAPE_FRAMES["D"], min=0)
    frame_E: IntProperty(name="E", default=DEFAULT_SHAPE_FRAMES["E"], min=0)
    frame_F: IntProperty(name="F", default=DEFAULT_SHAPE_FRAMES["F"], min=0)
    frame_G: IntProperty(name="G", default=DEFAULT_SHAPE_FRAMES["G"], min=0)
    frame_H: IntProperty(name="H", default=DEFAULT_SHAPE_FRAMES["H"], min=0)
    frame_closed: IntProperty(name="閉", default=DEFAULT_OPENNESS4_FRAMES["closed"], min=0)
    frame_small: IntProperty(name="小", default=DEFAULT_OPENNESS4_FRAMES["small"], min=0)
    frame_mid: IntProperty(name="中", default=DEFAULT_OPENNESS4_FRAMES["mid"], min=0)
    frame_half: IntProperty(name="半開", default=DEFAULT_OPENNESS3_FRAMES["half"], min=0)
    frame_open: IntProperty(name="大/開", default=DEFAULT_OPENNESS4_FRAMES["open"], min=0)
    frame_open3: IntProperty(name="開", default=DEFAULT_OPENNESS3_FRAMES["open"], min=0)
    frame_N: IntProperty(name="ん", default=DEFAULT_ANIME_FRAMES["N"], min=0)
    frame_a: IntProperty(name="あ", default=DEFAULT_ANIME_FRAMES["a"], min=0)
    frame_i: IntProperty(name="い", default=DEFAULT_ANIME_FRAMES["i"], min=0)
    frame_u: IntProperty(name="う", default=DEFAULT_ANIME_FRAMES["u"], min=0)
    frame_e: IntProperty(name="え", default=DEFAULT_ANIME_FRAMES["e"], min=0)
    frame_o: IntProperty(name="お", default=DEFAULT_ANIME_FRAMES["o"], min=0)


class LIPSYNC2D_OT_bake(Operator):
    bl_idname = "lipsync2d.bake"
    bl_label = "Bake Lip-Sync"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.lipsync_2d
        if props.mouth_set == "openness4":
            shape_frames = {
                "closed": int(props.frame_closed),
                "small": int(props.frame_small),
                "mid": int(props.frame_mid),
                "open": int(props.frame_open),
            }
        elif props.mouth_set == "openness3":
            shape_frames = {
                "closed": int(props.frame_closed),
                "half": int(props.frame_half),
                "open": int(props.frame_open3),
            }
        elif props.mouth_set == "anime":
            shape_frames = {v: int(getattr(props, f"frame_{v}")) for v in ANIME_VOWELS}
        else:
            shape_frames = {s: int(getattr(props, f"frame_{s}")) for s in RHUBARB_SHAPES}
        strip_name = "" if props.vse_strip == "__NONE__" else props.vse_strip
        try:
            _res, n_keys, _mode = run_bake(
                context,
                source_mode=props.source,
                strip_name=strip_name,
                audio_path=props.audio_file,
                score_path=props.score_file,
                score_track=props.score_track,
                start_frame=props.start_frame,
                target_mode=props.target,
                gp_layer=props.gp_layer,
                shape_frames=shape_frames,
                mouth_set=props.mouth_set,
                denoise=props.denoise,
                smooth_shapes=props.smooth_shapes,
                include_curves=props.include_curves,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self.report({"INFO"}, f"Baked {n_keys} mouth keys.")
        return {"FINISHED"}


def _draw_main_panel(layout, context) -> None:
    props = context.scene.lipsync_2d
    layout.use_property_split = True
    layout.use_property_decorate = False

    row = layout.row(align=True)
    row.use_property_split = False
    row.prop(props, "source", expand=True)
    layout.separator(factor=0.4)

    if props.source == "VSE":
        layout.prop(props, "vse_strip", text="Strip")
    elif props.source == "SCORE":
        layout.prop(props, "score_file", text="Score")
        layout.prop(props, "score_track", text="Track")
        layout.prop(props, "start_frame", text="Start")
    else:
        layout.prop(props, "audio_file", text="File")
        layout.prop(props, "start_frame", text="Start")

    layout.prop(props, "target", text="Target")
    obj = context.active_object
    is_gp = props.target == "GREASE_PENCIL" or (
        props.target == "AUTO" and obj is not None and obj.type in ("GREASEPENCIL", "GPENCIL")
    )
    is_sk = props.target == "SHAPE_KEYS" or (
        props.target == "AUTO"
        and obj is not None
        and obj.type == "MESH"
        and getattr(obj.data, "shape_keys", None) is not None
    )

    if is_gp:
        layout.prop(props, "mouth_set", text="Mouths")
        layout.prop(props, "gp_layer", text="Layer")
    elif is_sk:
        row = layout.row(align=True)
        row.prop(props, "smooth_shapes")
        row.prop(props, "include_curves")
    else:
        layout.prop(props, "mouth_set", text="Mouths")
        layout.prop(props, "include_curves")

    layout.prop(props, "denoise", text="Denoise")
    layout.separator(factor=0.6)

    row = layout.row()
    row.scale_y = 1.35
    row.operator("lipsync2d.bake", icon="SPEAKER")


def _draw_frame_map_panel(layout, context) -> None:
    props = context.scene.lipsync_2d
    if props.mouth_set == "openness4":
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for prop_name, label in (("frame_closed", "閉"), ("frame_small", "小"), ("frame_mid", "中"), ("frame_open", "大")):
            grid.prop(props, prop_name, text=label)
    elif props.mouth_set == "openness3":
        grid = layout.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
        for prop_name, label in (("frame_closed", "閉"), ("frame_half", "半開"), ("frame_open3", "開")):
            grid.prop(props, prop_name, text=label)
    elif props.mouth_set == "anime":
        grid = layout.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
        for v, label in (("N", "ん"), ("a", "あ"), ("i", "い"), ("u", "う"), ("e", "え"), ("o", "お")):
            grid.prop(props, f"frame_{v}", text=label)
    else:
        grid = layout.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
        for shape in RHUBARB_SHAPES:
            grid.prop(props, f"frame_{shape}", text=shape)


class LIPSYNC2D_PT_view3d(Panel):
    bl_label = "LipSync 2D"
    bl_idname = "LIPSYNC2D_PT_view3d"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "LipSync"

    def draw(self, context):
        _draw_main_panel(self.layout, context)


class LIPSYNC2D_PT_view3d_frames(Panel):
    bl_label = "Mouth Frames"
    bl_idname = "LIPSYNC2D_PT_view3d_frames"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "LipSync"
    bl_parent_id = "LIPSYNC2D_PT_view3d"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        props = context.scene.lipsync_2d
        obj = context.active_object
        return props.target == "GREASE_PENCIL" or (
            props.target == "AUTO" and obj is not None and obj.type in ("GREASEPENCIL", "GPENCIL")
        )

    def draw(self, context):
        _draw_frame_map_panel(self.layout, context)


class LIPSYNC2D_PT_sequencer(Panel):
    bl_label = "LipSync 2D"
    bl_idname = "LIPSYNC2D_PT_sequencer"
    bl_space_type = "SEQUENCE_EDITOR"
    bl_region_type = "UI"
    bl_category = "LipSync"

    def draw(self, context):
        _draw_main_panel(self.layout, context)


class LIPSYNC2D_PT_sequencer_frames(Panel):
    bl_label = "Mouth Frames"
    bl_idname = "LIPSYNC2D_PT_sequencer_frames"
    bl_space_type = "SEQUENCE_EDITOR"
    bl_region_type = "UI"
    bl_category = "LipSync"
    bl_parent_id = "LIPSYNC2D_PT_sequencer"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return LIPSYNC2D_PT_view3d_frames.poll(context)

    def draw(self, context):
        _draw_frame_map_panel(self.layout, context)


_CLASSES = (
    LipSync2DProperties,
    LIPSYNC2D_OT_bake,
    LIPSYNC2D_PT_view3d,
    LIPSYNC2D_PT_view3d_frames,
    LIPSYNC2D_PT_sequencer,
    LIPSYNC2D_PT_sequencer_frames,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.lipsync_2d = PointerProperty(type=LipSync2DProperties)


def unregister():
    clear_model_cache()
    if hasattr(bpy.types.Scene, "lipsync_2d"):
        del bpy.types.Scene.lipsync_2d
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
