"""渲染「和熙 143㎡A」全屋 8 个空间的纯毛坯白模推门首尾帧（共 16 张 1280×720）
并导出结构化坐标 JSON（route_all8.json）供右上角动态户型雷达小地图直接绑定。
"""
import bpy
import json
import math
import time
from pathlib import Path
from mathutils import Vector

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("/Users/Jingx/work/AI视频/图生视频/assets_cc0")
TEX_CUSTOM = Path("/Users/Jingx/.gemini/antigravity/brain/5a77e9ea-df3c-498c-8cc0-9724b384d99e/scratch/textures")
OUT_DIR = PIPELINE_ROOT / "cache" / "bare_shell_all8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"

prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = (dev.type == "METAL")
scene.cycles.device = "GPU"
scene.cycles.samples = 36
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.025
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8

scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 94

try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium Contrast"
except Exception:
    scene.view_settings.view_transform = "Filmic"
scene.view_settings.exposure = 0.05

# HDRI World
world = bpy.data.worlds.new("BareAll8HDRI")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wl = world.node_tree.links
wn.clear()
w_out = wn.new("ShaderNodeOutputWorld")
w_bg = wn.new("ShaderNodeBackground")
w_bg.inputs["Strength"].default_value = 1.65
w_env = wn.new("ShaderNodeTexEnvironment")
w_env.image = bpy.data.images.load(str(ASSETS / "hdri/kloofendal_28d_misty_puresky_2k.hdr"))
wl.new(w_env.outputs["Color"], w_bg.inputs["Color"])
wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])


def make_mat(name, color, roughness=0.86, metallic=0.0, transmission=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Transmission Weight" in bsdf.inputs and transmission > 0:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    return mat


def make_image_mat(name, img_path, emission_strength=1.55):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = mat.node_tree.nodes
    l = mat.node_tree.links
    bsdf = n.get("Principled BSDF")
    tex = n.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(img_path))
    l.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 1.0
    l.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


M_FLOOR = make_mat("BareFloor", (0.46, 0.45, 0.43), roughness=0.88)
M_WALL = make_mat("BareWall", (0.76, 0.75, 0.72), roughness=0.90)
M_CEIL = make_mat("BareCeil", (0.68, 0.67, 0.65), roughness=0.92)
M_FRAME = make_mat("Frame", (0.06, 0.06, 0.065), roughness=0.35, metallic=0.8)
M_GLASS = make_mat("Glass", (0.94, 0.97, 0.98), roughness=0.02, transmission=0.94)
M_EXT = make_image_mat("Exterior", TEX_CUSTOM / "exterior_skyline.jpg", emission_strength=1.55)


def add_box(name, x, y, z, sx, sy, sz, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, z))
    o = bpy.context.active_object
    o.name = name
    o.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(mat)
    return o


def add_wall(name, x0, y0, x1, y1, h=2.95, thick=0.18, mat=M_WALL):
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 0.02:
        return None
    ang = math.atan2(dy, dx)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, h / 2.0), rotation=(0, 0, ang))
    o = bpy.context.active_object
    o.name = name
    o.scale = (length, thick, h)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(mat)
    return o


def add_doorway_wall(name, x0, y0, x1, y1, d_start, d_end, h=2.95, door_h=2.25, thick=0.18):
    """Wall from (x0,y0) to (x1,y1) with a clean open doorway from fractional/meter offsets d_start..d_end."""
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    ang = math.atan2(dy, dx)
    # Segment before door
    if d_start > 0.05:
        add_wall(f"{name}_A", x0, y0, x0 + ux * d_start, y0 + uy * d_start, h, thick)
    # Segment after door
    if L - d_end > 0.05:
        add_wall(f"{name}_B", x0 + ux * d_end, y0 + uy * d_end, x1, y1, h, thick)
    # Header above doorway
    hd_h = h - door_h
    if hd_h > 0.05:
        dm = (d_start + d_end) * 0.5
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(x0 + ux * dm, y0 + uy * dm, door_h + hd_h * 0.5),
            rotation=(0, 0, ang),
        )
        o = bpy.context.active_object
        o.name = f"{name}_Hdr"
        o.scale = (d_end - d_start, thick, hd_h)
        bpy.ops.object.transform_apply(scale=True)
        o.data.materials.append(M_WALL)


def add_window_wall(name, x0, y0, x1, y1, h=2.95, sill=0.14, panes=4):
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    ang = math.atan2(dy, dx)
    if sill > 0.02:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, sill / 2.0), rotation=(0, 0, ang))
        o = bpy.context.active_object
        o.scale = (length, 0.18, sill)
        bpy.ops.object.transform_apply(scale=True)
        o.data.materials.append(M_WALL)
    head_h = 0.24
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, h - head_h / 2.0), rotation=(0, 0, ang))
    o = bpy.context.active_object
    o.scale = (length, 0.18, head_h)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(M_WALL)
    win_h = h - sill - head_h
    win_zc = sill + win_h / 2.0
    for i in range(panes + 1):
        t = i / panes
        mx, my = x0 + dx * t, y0 + dy * t
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(mx, my, win_zc), rotation=(0, 0, ang))
        m = bpy.context.active_object
        m.scale = (0.055, 0.09, win_h)
        bpy.ops.object.transform_apply(scale=True)
        m.data.materials.append(M_FRAME)
    for rz in (sill + 0.025, h - head_h - 0.025):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, rz), rotation=(0, 0, ang))
        r = bpy.context.active_object
        r.scale = (length, 0.09, 0.05)
        bpy.ops.object.transform_apply(scale=True)
        r.data.materials.append(M_FRAME)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, win_zc), rotation=(0, 0, ang))
    g = bpy.context.active_object
    g.scale = (length - 0.06, 0.014, win_h - 0.06)
    bpy.ops.object.transform_apply(scale=True)
    g.data.materials.append(M_GLASS)


# ---------------------------------------------------------------------------
# Full 1:1 和熙 143㎡A Pure Bare-Shell Architecture (17.50m x 11.65m)
# ---------------------------------------------------------------------------
H = 2.95

# Exterior skyline planes South & North
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(8.75, -7.2, 3.0), rotation=(math.pi / 2, 0, 0))
s_sky = bpy.context.active_object
s_sky.scale = (34.0, 14.0, 1.0)
bpy.ops.object.transform_apply(scale=True)
s_sky.data.materials.append(M_EXT)

bpy.ops.mesh.primitive_plane_add(size=1.0, location=(8.75, 19.0, 3.0), rotation=(math.pi / 2, 0, math.pi))
n_sky = bpy.context.active_object
n_sky.scale = (34.0, 14.0, 1.0)
bpy.ops.object.transform_apply(scale=True)
n_sky.data.materials.append(M_EXT)

add_box("FloorSlab", 8.75, 5.825, -0.05, 18.0, 12.0, 0.10, M_FLOOR)
add_box("CeilingSlab", 8.75, 5.825, H + 0.06, 18.0, 12.0, 0.12, M_CEIL)

# South facade
add_wall("W_S_Bath", 0.0, 0.0, 1.8, 0.0, H)
add_window_wall("Win_SW_Bed", 1.8, 0.0, 5.3, 0.0, H, sill=0.32, panes=3)
add_window_wall("Win_Living", 5.3, 0.0, 10.7, 0.0, H, sill=0.14, panes=4)
add_window_wall("Win_Balcony", 10.7, 0.0, 13.7, 0.0, H, sill=0.14, panes=3)
add_window_wall("Win_Master", 13.7, 0.0, 17.5, 0.0, H, sill=0.22, panes=3)

# West & East perimeter
add_wall("W_West_Lower", 0.0, 0.0, 0.0, 4.4, H)
add_wall("W_West_Foyer", 3.7, 4.4, 3.7, 8.9, H)
add_wall("W_East", 17.5, 0.0, 17.5, 9.9, H)

# North facade
add_window_wall("Win_Kitchen", 5.5, 11.65, 9.4, 11.65, H, sill=0.92, panes=3)
add_wall("W_Kit_W", 5.5, 8.9, 5.5, 11.65, H)
add_wall("W_Kit_E", 9.4, 8.9, 9.4, 11.65, H)
add_wall("W_N_Foyer", 3.7, 8.9, 5.5, 8.9, H)
add_wall("W_N_Mid", 9.4, 9.9, 12.5, 9.9, H)
add_window_wall("Win_NBed", 12.5, 9.9, 15.6, 9.9, H, sill=0.35, panes=3)
add_window_wall("Win_MBath", 15.6, 9.9, 17.5, 9.9, H, sill=1.05, panes=2)

# Interior partitions WITH clean doorway openings!
add_wall("W_SW_Bath", 1.8, 0.0, 1.8, 4.4, H)
add_doorway_wall("W_SW_North", 0.0, 4.4, 5.3, 4.4, 4.15, 5.15, H)      # Doorway into SW Suite
add_wall("W_Living_W", 5.3, 0.0, 5.3, 4.4, H)
add_wall("W_Living_E", 10.7, 1.4, 10.7, 4.6, H)
add_wall("W_SBed_N", 10.7, 4.6, 13.7, 4.6, H)
add_window_wall("Win_SBed_Balc", 10.7, 1.4, 13.7, 1.4, H, sill=0.08, panes=3)
add_wall("W_Master_W", 13.7, 0.0, 13.7, 5.1, H)
add_wall("W_Master_N", 13.7, 6.4, 15.6, 6.4, H)                          # Solid north wall of Master Suite
add_box("Beam_MasterPortal", 13.70, 5.75, H - 0.35, 0.20, 1.30, 0.70, M_WALL)  # Hallway doorway header into Master Suite
add_doorway_wall("W_MBath_S", 15.6, 6.4, 17.5, 6.4, 0.20, 1.05, H)      # Doorway into Master Bath
add_wall("W_MBath_W", 15.6, 6.4, 15.6, 9.9, H)
add_wall("W_NBed_W", 12.5, 6.4, 12.5, 9.9, H)
add_doorway_wall("W_NBed_S", 12.5, 6.4, 13.7, 6.4, 0.15, 1.05, H)       # Doorway into North Bed
add_wall("W_PubBath_W", 10.7, 6.4, 10.7, 9.9, H)
add_wall("W_PubBath_S", 10.7, 6.4, 12.5, 6.4, H)

# Structural portal beams
add_box("Beam_Hall", 8.0, 4.50, H - 0.16, 5.50, 0.24, 0.32, M_CEIL)
add_box("Beam_KitchenPortal", 7.45, 8.90, H - 0.18, 3.90, 0.22, 0.36, M_CEIL)
add_box("Beam_BalconyPortal", 10.70, 0.70, H - 0.18, 0.20, 1.40, 0.36, M_CEIL)

# Natural Daylight (all Area lights hidden from camera rays!)
bpy.ops.object.light_add(type="SUN", location=(8.0, -5.0, 12.0), rotation=(math.radians(54), math.radians(-16), math.radians(18)))
sun = bpy.context.active_object
sun.data.energy = 4.6
sun.data.angle = math.radians(3.5)

for nm, lx, ly, lz, en, sx, sy, rot in [
    ("WinFill_Liv",    8.0, -0.5, 1.5, 190, 4.8, 2.2, (math.radians(90), 0, 0)),
    ("WinFill_SW",     3.55, -0.5, 1.5, 130, 3.0, 2.0, (math.radians(90), 0, 0)),
    ("WinFill_Master", 15.6, -0.5, 1.5, 160, 3.4, 2.1, (math.radians(90), 0, 0)),
    ("WinFill_Kit",    7.45, 12.1, 1.8, 145, 3.4, 1.6, (math.radians(-90), 0, 0)),
    ("WinFill_NBed",   14.05, 10.4, 1.5, 140, 2.8, 2.0, (math.radians(-90), 0, 0)),
    ("WinFill_MBath",  16.55, 10.4, 1.8, 110, 1.6, 1.4, (math.radians(-90), 0, 0)),
]:
    bpy.ops.object.light_add(type="AREA", location=(lx, ly, lz), rotation=rot)
    o = bpy.context.active_object
    o.name = nm
    o.data.energy = en
    o.data.size = sx
    o.data.size_y = sy
    o.data.color = (0.90, 0.95, 1.0)
    o.visible_camera = False

for nm, lx, ly, lz, en, sz in [
    ("Ceil_Kit",    7.45, 10.25, 2.75, 55, 2.0),
    ("Ceil_Liv",    7.80, 2.65, 2.75, 65, 3.0),
    ("Ceil_Din",    8.00, 6.70, 2.75, 75, 2.8),
    ("Ceil_Balc",   12.20, 0.70, 2.75, 45, 1.6),
    ("Ceil_SW",     3.55, 2.20, 2.75, 60, 2.2),
    ("Ceil_NBed",   14.05, 8.15, 2.75, 60, 2.2),
    ("Ceil_Master", 15.55, 3.10, 2.75, 68, 2.6),
    ("Ceil_MBath",  16.55, 8.15, 2.75, 65, 1.6),
]:
    bpy.ops.object.light_add(type="AREA", location=(lx, ly, lz))
    o = bpy.context.active_object
    o.name = nm
    o.data.energy = en
    o.data.size = sz
    o.data.color = (0.96, 0.94, 0.91)
    o.visible_camera = False

# Camera
cam_data = bpy.data.cameras.new("All8Cam")
cam_data.sensor_width = 36.0
cam_obj = bpy.data.objects.new("All8Cam", cam_data)
bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

# 8-Room Doorway-to-Interior Route Definition (meters)
ROUTES = [
    {
        "shot_id": "01_kitchen",
        "title": "01 · U 形厨房",
        "rects": [[5.5, 8.9, 9.4, 11.65]],
        "start_cam": [7.45, 8.10, 1.44], "start_tgt": [7.45, 11.60, 1.18], "lens": 20.0,
        "end_cam":   [7.15, 9.80, 1.40], "end_tgt":   [7.95, 11.55, 1.14],
    },
    {
        "shot_id": "02_living",
        "title": "02 · 南向宽厅（已验证 92 分）",
        "rects": [[5.3, 0.0, 10.7, 4.8]],
        "start_cam": [8.10, 7.65, 1.44], "start_tgt": [7.85, 0.20, 1.24], "lens": 20.0,
        "end_cam":   [9.30, 4.35, 1.38], "end_tgt":   [6.50, 1.35, 1.15],
    },
    {
        "shot_id": "03_living_dining",
        "title": "03 · 通透客餐厅回望",
        "rects": [[5.3, 0.0, 10.7, 8.9]],
        "start_cam": [8.85, 1.20, 1.42], "start_tgt": [7.55, 8.90, 1.22], "lens": 20.0,
        "end_cam":   [8.20, 4.10, 1.40], "end_tgt":   [7.45, 9.60, 1.18],
    },
    {
        "shot_id": "04_balcony",
        "title": "04 · 生活阳台",
        "rects": [[10.7, 0.0, 13.7, 1.4]],
        "start_cam": [10.05, 0.72, 1.42], "start_tgt": [13.65, 0.70, 1.18], "lens": 20.0,
        "end_cam":   [11.70, 0.72, 1.40], "end_tgt":   [13.65, 0.62, 1.16],
    },
    {
        "shot_id": "05_sw_suite",
        "title": "05 · 南向次卧套房",
        "rects": [[0.0, 0.0, 5.3, 4.4]],
        "start_cam": [4.65, 4.95, 1.42], "start_tgt": [3.20, 0.20, 1.16], "lens": 20.0,
        "end_cam":   [4.45, 3.15, 1.38], "end_tgt":   [2.30, 0.55, 1.12],
    },
    {
        "shot_id": "06_north_bed",
        "title": "06 · 北向次卧",
        "rects": [[12.5, 6.4, 15.6, 9.9]],
        "start_cam": [13.10, 5.85, 1.42], "start_tgt": [14.40, 9.85, 1.18], "lens": 20.0,
        "end_cam":   [13.35, 7.65, 1.38], "end_tgt":   [14.85, 9.70, 1.14],
    },
    {
        "shot_id": "07_master_suite",
        "title": "07 · 南向主卧套房（过道推入）",
        "rects": [[13.7, 0.0, 17.5, 6.4]],
        "start_cam": [12.30, 5.72, 1.42], "start_tgt": [16.80, 5.45, 1.22], "lens": 20.0,
        "end_cam":   [15.25, 4.45, 1.38], "end_tgt":   [15.45, 0.35, 1.15],
    },
    {
        "shot_id": "08_master_bath",
        "title": "08 · 主卧卫浴",
        "rects": [[15.6, 6.4, 17.5, 9.9]],
        "start_cam": [16.22, 5.85, 1.42], "start_tgt": [16.65, 9.85, 1.18], "lens": 19.0,
        "end_cam":   [16.25, 7.45, 1.40], "end_tgt":   [16.85, 9.80, 1.16],
    },
]

(OUT_DIR / "route_all8.json").write_text(json.dumps(ROUTES, ensure_ascii=False, indent=2), encoding="utf-8")

t_all = time.time()
for r in ROUTES:
    sid = r["shot_id"]
    cam_data.lens = r["lens"]
    for tag, ck, tk in [("start", "start_cam", "start_tgt"), ("end", "end_cam", "end_tgt")]:
        t0 = time.time()
        pos, tgt = Vector(r[ck]), Vector(r[tk])
        cam_obj.location = pos
        cam_obj.rotation_euler = (tgt - pos).to_track_quat("-Z", "Y").to_euler()
        out_p = OUT_DIR / f"{sid}_{tag}.jpg"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {sid}_{tag} in {time.time() - t0:.2f}s", flush=True)

print(f"ALL 16 BARE-SHELL FRAMES DONE in {time.time() - t_all:.1f}s", flush=True)
