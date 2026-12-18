"""渲染「和熙 143㎡A」客厅纯毛坯白模（无任何家具）的门口起始帧与室内终点帧。

用于路线 A 最小闭环验证：
  - start_doorway.jpg : 站在客餐厅/玄关门洞入口处望向南向宽厅
  - end_interior.jpg  : 沿中轴线向前推入客厅内部 3.25 米，微微右转看向沙发区与南向落地窗
"""
import bpy
import math
import time
from pathlib import Path
from mathutils import Vector

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("/Users/Jingx/work/AI视频/图生视频/assets_cc0")
TEX_CUSTOM = Path("/Users/Jingx/.gemini/antigravity/brain/5a77e9ea-df3c-498c-8cc0-9724b384d99e/scratch/textures")
OUT_DIR = PIPELINE_ROOT / "cache" / "bare_shell_living"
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
scene.cycles.samples = 48
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.02
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8

scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 95

try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium Contrast"
except Exception:
    scene.view_settings.view_transform = "Filmic"
scene.view_settings.exposure = 0.05

# HDRI World
world = bpy.data.worlds.new("BareShellHDRI")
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


def make_mat(name, color, roughness=0.85, metallic=0.0, transmission=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Transmission Weight" in bsdf.inputs and transmission > 0:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    return mat


def make_image_mat(name, img_path, emission_strength=1.5):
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


M_CONCRETE_FLOOR = make_mat("BareConcreteFloor", (0.46, 0.45, 0.43), roughness=0.88)
M_BARE_WALL = make_mat("BarePlasterWall", (0.76, 0.75, 0.72), roughness=0.90)
M_BARE_CEIL = make_mat("BareConcreteCeil", (0.68, 0.67, 0.65), roughness=0.92)
M_FRAME = make_mat("WindowFrame", (0.06, 0.06, 0.065), roughness=0.35, metallic=0.8)
M_GLASS = make_mat("WindowGlass", (0.94, 0.97, 0.98), roughness=0.02, transmission=0.94)
M_EXTERIOR = make_image_mat("Exterior", TEX_CUSTOM / "exterior_skyline.jpg", emission_strength=1.55)


def add_box(name, x, y, z, sx, sy, sz, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, z))
    o = bpy.context.active_object
    o.name = name
    o.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(mat)
    return o


def add_wall(name, x0, y0, x1, y1, h=2.95, thick=0.18, mat=M_BARE_WALL):
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    ang = math.atan2(dy, dx)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, h / 2.0), rotation=(0, 0, ang))
    o = bpy.context.active_object
    o.name = name
    o.scale = (length, thick, h)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(mat)
    return o


def add_window_wall(name, x0, y0, x1, y1, h=2.95, sill=0.14, panes=4):
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    ang = math.atan2(dy, dx)
    ux, uy = dx / length, dy / length
    # Bottom sill
    if sill > 0.02:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, sill / 2.0), rotation=(0, 0, ang))
        o = bpy.context.active_object
        o.scale = (length, 0.18, sill)
        bpy.ops.object.transform_apply(scale=True)
        o.data.materials.append(M_BARE_WALL)
    # Top header beam
    head_h = 0.24
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, h - head_h / 2.0), rotation=(0, 0, ang))
    o = bpy.context.active_object
    o.scale = (length, 0.18, head_h)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(M_BARE_WALL)
    # Mullions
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
    # Top/bottom frame rail
    for rz in (sill + 0.025, h - head_h - 0.025):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, rz), rotation=(0, 0, ang))
        r = bpy.context.active_object
        r.scale = (length, 0.09, 0.05)
        bpy.ops.object.transform_apply(scale=True)
        r.data.materials.append(M_FRAME)
    # Glass
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, win_zc), rotation=(0, 0, ang))
    g = bpy.context.active_object
    g.scale = (length - 0.06, 0.014, win_h - 0.06)
    bpy.ops.object.transform_apply(scale=True)
    g.data.materials.append(M_GLASS)


# 1:1 和熙 143㎡A 客厅 + 餐厅 + 阳台 毛坯结构壳
H = 2.95
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(8.75, -7.2, 3.0), rotation=(math.pi / 2, 0, 0))
sky = bpy.context.active_object
sky.scale = (34.0, 14.0, 1.0)
bpy.ops.object.transform_apply(scale=True)
sky.data.materials.append(M_EXTERIOR)

add_box("FloorSlab", 8.75, 5.825, -0.05, 18.0, 12.0, 0.10, M_CONCRETE_FLOOR)
add_box("CeilingSlab", 8.75, 5.825, H + 0.06, 18.0, 12.0, 0.12, M_BARE_CEIL)

# Structural walls around Living + Dining + Balcony
add_window_wall("Win_Living", 5.3, 0.0, 10.7, 0.0, H, sill=0.14, panes=4)
add_window_wall("Win_Balcony", 10.7, 0.0, 13.7, 0.0, H, sill=0.14, panes=3)
add_window_wall("Win_SBed_Balc", 10.7, 1.4, 13.7, 1.4, H, sill=0.08, panes=3)

add_wall("W_Living_W", 5.3, 0.0, 5.3, 4.4, H)
add_wall("W_SW_North", 3.7, 4.4, 5.3, 4.4, H)
add_wall("W_West_Foyer", 3.7, 4.4, 3.7, 8.9, H)
add_wall("W_Living_E", 10.7, 1.4, 10.7, 4.6, H)
add_wall("W_SBed_N", 10.7, 4.6, 13.7, 4.6, H)
add_wall("W_PubBath_W", 10.7, 6.4, 10.7, 9.9, H)
add_wall("W_PubBath_S", 10.7, 6.4, 12.5, 6.4, H)
add_wall("W_Master_W", 13.7, 0.0, 13.7, 5.1, H)
add_wall("W_Kit_W", 5.5, 8.9, 5.5, 11.65, H)
add_wall("W_Kit_E", 9.4, 8.9, 9.4, 11.65, H)
add_wall("W_North_Close", 3.7, 8.9, 5.5, 8.9, H)
add_wall("W_North_Close2", 9.4, 8.9, 10.7, 8.9, H)

# Authentic structural cross-beam between dining & living hall (y=4.5) and balcony portal header (x=10.7, y=0..1.4)
add_box("Beam_Hall", 8.0, 4.50, H - 0.16, 5.50, 0.24, 0.32, M_BARE_CEIL)
add_box("Beam_BalconyPortal", 10.70, 0.70, H - 0.18, 0.20, 1.40, 0.36, M_BARE_CEIL)

# Natural Daylight
bpy.ops.object.light_add(type="SUN", location=(8.0, -5.0, 12.0), rotation=(math.radians(54), math.radians(-16), math.radians(18)))
sun = bpy.context.active_object
sun.data.energy = 4.6
sun.data.angle = math.radians(3.5)

bpy.ops.object.light_add(type="AREA", location=(8.0, -0.5, 1.5), rotation=(math.radians(90), 0, 0))
fill = bpy.context.active_object
fill.data.energy = 190
fill.data.size = 4.8
fill.data.size_y = 2.2
fill.data.color = (0.90, 0.95, 1.0)
fill.visible_camera = False

bpy.ops.object.light_add(type="AREA", location=(8.0, 6.5, 2.75))
fill2 = bpy.context.active_object
fill2.data.energy = 85
fill2.data.size = 3.2
fill2.data.color = (0.96, 0.95, 0.93)
fill2.visible_camera = False

# Camera
cam_data = bpy.data.cameras.new("BareCam")
cam_data.sensor_width = 36.0
cam_obj = bpy.data.objects.new("BareCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

SHOTS = [
    # 门口起始帧：站在客餐厅门洞前，顶部结构横梁自然框出客厅入口，直望南向宽厅与阳台门洞
    ("start_doorway", (8.10, 7.65, 1.44), (7.85, 0.20, 1.24), 20.0),
    # 室内终点帧：沿中轴线向前推入客厅内部 3.4m，自然微右转展现完整沙发墙、落地窗与地面尺度
    ("end_interior",  (9.30, 4.35, 1.38), (6.50, 1.35, 1.15), 20.0),
]

for name, pos, tgt, mm in SHOTS:
    t0 = time.time()
    cam_obj.location = Vector(pos)
    cam_obj.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = mm
    out_p = OUT_DIR / f"{name}.jpg"
    scene.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {name} in {time.time() - t0:.2f}s -> {out_p}", flush=True)
