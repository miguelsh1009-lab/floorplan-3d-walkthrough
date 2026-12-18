"""和熙 143㎡A 现代极简精装 3D 场景与 Cycles Metal GPU 渲染脚本。

融合 Edinburgh-Through-the-Lens 工程实践：
- Poly Haven CC0 2K PBR 真实贴图（Diffuse / Normal / Roughness）与 2K 天空 HDRI
- 高模 CC0 仿真绿植与陶瓷摆件
- Take 电影级弧线运镜、真实 Cycles 景深跟焦与分房间曝光微调（trim）
- 支持 `--preview` 快速单机位校样模式
"""
import bpy
import bmesh
import math
import os
import sys
import time
from pathlib import Path
from mathutils import Vector

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT / "src"))
from itinerary import HEXI_TAKES

ASSETS = Path("/Users/Jingx/work/AI视频/图生视频/assets_cc0")
TEX_CUSTOM = Path("/Users/Jingx/.gemini/antigravity/brain/5a77e9ea-df3c-498c-8cc0-9724b384d99e/scratch/textures")
OUT_DIR = PIPELINE_ROOT / "cache" / "frames_hexi_pro"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PREVIEW_ONLY = "--preview" in sys.argv
BASE_EXPOSURE = 0.02

# ---------------------------------------------------------------------------
# Reset & Configure Cycles on Apple Silicon Metal GPU
# ---------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"

prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = (dev.type == "METAL")
scene.cycles.device = "GPU"
scene.cycles.samples = 40 if PREVIEW_ONLY else 24
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.022
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 3
scene.cycles.transmission_bounces = 4
scene.cycles.transparent_max_bounces = 6

scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 94
scene.render.fps = 24

try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    scene.view_settings.view_transform = "Filmic"
scene.view_settings.exposure = BASE_EXPOSURE

# Real 2K CC0 Daylight Sky HDRI World
world = bpy.data.worlds.new("HexiProHDRI")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wl = world.node_tree.links
wn.clear()
w_out = wn.new("ShaderNodeOutputWorld")
w_bg = wn.new("ShaderNodeBackground")
w_bg.inputs["Strength"].default_value = 1.55
w_env = wn.new("ShaderNodeTexEnvironment")
w_env.image = bpy.data.images.load(str(ASSETS / "hdri/kloofendal_28d_misty_puresky_2k.hdr"))
w_tc = wn.new("ShaderNodeTexCoord")
w_mp = wn.new("ShaderNodeMapping")
w_mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(40))
wl.new(w_tc.outputs["Generated"], w_mp.inputs["Vector"])
wl.new(w_mp.outputs["Vector"], w_env.inputs["Vector"])
wl.new(w_env.outputs["Color"], w_bg.inputs["Color"])
wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

# ---------------------------------------------------------------------------
# Real 2K PBR Material Builders (Diffuse + Normal + Roughness)
# ---------------------------------------------------------------------------
def load_pbr_mat(name, folder: Path, scale=(0.5, 0.5, 0.5), base_tint=None, tint_fac=0.0,
                 rough_mult=1.0, normal_str=0.65, sheen=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = mat.node_tree.nodes
    l = mat.node_tree.links
    bsdf = n.get("Principled BSDF")
    if "Sheen Weight" in bsdf.inputs and sheen > 0:
        bsdf.inputs["Sheen Weight"].default_value = sheen

    tc = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    l.new(tc.outputs["Object"], mp.inputs["Vector"])

    def find_map(prefix):
        for ext in ("jpg", "png", "exr"):
            p = folder / f"{prefix}.{ext}"
            if p.exists():
                return p
        return None

    diff_p = find_map("Diffuse")
    if diff_p and tint_fac < 0.99:
        tex_d = n.new("ShaderNodeTexImage")
        tex_d.image = bpy.data.images.load(str(diff_p))
        tex_d.projection = "BOX"
        tex_d.projection_blend = 0.2
        l.new(mp.outputs["Vector"], tex_d.inputs["Vector"])
        if base_tint is not None and tint_fac > 0:
            mix = n.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MIX"
            mix.inputs["Factor"].default_value = tint_fac
            mix.inputs["B"].default_value = (*base_tint, 1.0)
            l.new(tex_d.outputs["Color"], mix.inputs["A"])
            l.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            l.new(tex_d.outputs["Color"], bsdf.inputs["Base Color"])
    elif base_tint is not None:
        bsdf.inputs["Base Color"].default_value = (*base_tint, 1.0)

    rough_p = find_map("Rough")
    if rough_p:
        tex_r = n.new("ShaderNodeTexImage")
        tex_r.image = bpy.data.images.load(str(rough_p))
        tex_r.image.colorspace_settings.name = "Non-Color"
        tex_r.projection = "BOX"
        tex_r.projection_blend = 0.2
        l.new(mp.outputs["Vector"], tex_r.inputs["Vector"])
        if rough_mult != 1.0:
            mm = n.new("ShaderNodeMath")
            mm.operation = "MULTIPLY"
            mm.use_clamp = True
            mm.inputs[1].default_value = rough_mult
            l.new(tex_r.outputs["Color"], mm.inputs[0])
            l.new(mm.outputs["Value"], bsdf.inputs["Roughness"])
        else:
            l.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    nor_p = find_map("nor_gl")
    if nor_p:
        tex_n = n.new("ShaderNodeTexImage")
        tex_n.image = bpy.data.images.load(str(nor_p))
        tex_n.image.colorspace_settings.name = "Non-Color"
        tex_n.projection = "BOX"
        tex_n.projection_blend = 0.2
        nmap = n.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_str
        l.new(mp.outputs["Vector"], tex_n.inputs["Vector"])
        l.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        l.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_simple_mat(name, color, roughness=0.5, metallic=0.0, transmission=0.0, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Transmission Weight" in bsdf.inputs and transmission > 0:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if emission and emission_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_image_mat(name, img_path, roughness=0.72, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = mat.node_tree.nodes
    l = mat.node_tree.links
    bsdf = n.get("Principled BSDF")
    tex = n.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(img_path))
    l.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_strength > 0:
        l.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_sheer_curtain_mat():
    mat = bpy.data.materials.new("SheerCurtain")
    mat.use_nodes = True
    n = mat.node_tree.nodes
    l = mat.node_tree.links
    n.clear()
    out = n.new("ShaderNodeOutputMaterial")
    mix = n.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.44
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.97, 0.95, 0.91, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Alpha"].default_value = 0.70
    trans = n.new("ShaderNodeBsdfTranslucent")
    trans.inputs["Color"].default_value = (1.0, 0.96, 0.90, 1.0)
    l.new(bsdf.outputs["BSDF"], mix.inputs[1])
    l.new(trans.outputs["BSDF"], mix.inputs[2])
    l.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


# Modern Minimalist 2K PBR Palette (all backed by real Poly Haven normal/roughness maps)
M_FLOOR_OAK = load_pbr_mat("OakFloorPBR", ASSETS / "textures/wood_floor", scale=(0.45, 0.45, 0.45), base_tint=(0.66, 0.50, 0.34), tint_fac=0.25, rough_mult=0.72, normal_str=0.85)
M_WALL = load_pbr_mat("CreamPlasterPBR", ASSETS / "textures/painted_plaster_wall", scale=(0.45, 0.45, 0.45), base_tint=(0.86, 0.82, 0.76), tint_fac=0.72, rough_mult=0.95, normal_str=0.30)
M_SAGE_WALL = load_pbr_mat("SagePlasterPBR", ASSETS / "textures/painted_plaster_wall", scale=(0.45, 0.45, 0.45), base_tint=(0.48, 0.54, 0.45), tint_fac=0.85, rough_mult=0.95, normal_str=0.30)
M_OAK_CAB = load_pbr_mat("OakCabinetPBR", ASSETS / "textures/kitchen_wood", scale=(0.55, 0.55, 0.55), base_tint=(0.55, 0.38, 0.24), tint_fac=0.35, rough_mult=0.82, normal_str=0.55)
M_WALNUT = load_pbr_mat("WalnutPBR", ASSETS / "textures/kitchen_wood", scale=(0.6, 0.6, 0.6), base_tint=(0.20, 0.12, 0.07), tint_fac=0.72, rough_mult=0.72, normal_str=0.45)
M_STONE_WHITE = load_pbr_mat("MarbleCounterPBR", ASSETS / "textures/marble_01", scale=(0.5, 0.5, 0.5), base_tint=(0.90, 0.88, 0.85), tint_fac=0.35, rough_mult=0.40, normal_str=0.28)
M_TRAVERTINE = load_pbr_mat("TravertinePBR", ASSETS / "textures/marble_01", scale=(0.65, 0.65, 0.65), base_tint=(0.74, 0.67, 0.58), tint_fac=0.65, rough_mult=0.85, normal_str=0.45)
M_TILE_FLOOR = load_pbr_mat("LimestoneTilePBR", ASSETS / "textures/floor_tiles_06", scale=(0.55, 0.55, 0.55), base_tint=(0.78, 0.74, 0.68), tint_fac=0.45, rough_mult=0.62, normal_str=0.55)
M_SOFA_CREAM = load_pbr_mat("BoucleCreamPBR", ASSETS / "textures/cotton_jersey", scale=(2.8, 2.8, 2.8), base_tint=(0.87, 0.84, 0.78), tint_fac=0.88, rough_mult=1.0, normal_str=0.55, sheen=0.42)
M_TERRACOTTA = load_pbr_mat("TerracottaPBR", ASSETS / "textures/cotton_jersey", scale=(2.6, 2.6, 2.6), base_tint=(0.58, 0.19, 0.08), tint_fac=0.90, rough_mult=0.95, normal_str=0.50, sheen=0.38)
M_CARAMEL = load_pbr_mat("CaramelPBR", ASSETS / "textures/cotton_jersey", scale=(2.6, 2.6, 2.6), base_tint=(0.56, 0.34, 0.18), tint_fac=0.90, rough_mult=0.95, normal_str=0.50, sheen=0.35)
M_SAGE_FABRIC = load_pbr_mat("SageFabricPBR", ASSETS / "textures/cotton_jersey", scale=(2.6, 2.6, 2.6), base_tint=(0.30, 0.37, 0.27), tint_fac=0.90, rough_mult=0.95, normal_str=0.50, sheen=0.35)
M_BED_LINEN = load_pbr_mat("BedLinenPBR", ASSETS / "textures/cotton_jersey", scale=(3.2, 3.2, 3.2), base_tint=(0.92, 0.90, 0.86), tint_fac=0.92, rough_mult=1.0, normal_str=0.45, sheen=0.32)
M_RUG = load_pbr_mat("RugPBR", ASSETS / "textures/cotton_jersey", scale=(1.4, 1.4, 1.4), base_tint=(0.74, 0.70, 0.64), tint_fac=0.85, rough_mult=1.1, normal_str=0.95, sheen=0.25)

M_CEIL = make_simple_mat("CeilingWhite", (0.93, 0.91, 0.88), roughness=0.86)
M_BLACK_METAL = make_simple_mat("BlackMetal", (0.04, 0.04, 0.045), roughness=0.26, metallic=0.88)
M_CHROME = make_simple_mat("Chrome", (0.88, 0.90, 0.92), roughness=0.08, metallic=0.98)
M_GLASS = make_simple_mat("Glass", (0.92, 0.96, 0.97), roughness=0.02, transmission=0.94)
M_MIRROR = make_simple_mat("Mirror", (0.95, 0.96, 0.97), roughness=0.01, metallic=0.99)
M_LED_WARM = make_simple_mat("LEDWarm", (1.0, 0.90, 0.72), roughness=0.2, emission=(1.0, 0.88, 0.68), emission_strength=9.5)
M_GLOBE_LAMP = make_simple_mat("GlobeLamp", (1.0, 0.94, 0.82), roughness=0.15, emission=(1.0, 0.91, 0.72), emission_strength=11.0)
M_PORCELAIN = make_simple_mat("Porcelain", (0.95, 0.95, 0.95), roughness=0.08)
M_FRIDGE = make_simple_mat("FridgeMatte", (0.72, 0.73, 0.74), roughness=0.24, metallic=0.45)
M_BOOK1 = make_simple_mat("Book1", (0.18, 0.20, 0.22), roughness=0.65)
M_BOOK2 = make_simple_mat("Book2", (0.64, 0.56, 0.46), roughness=0.65)
M_CURTAIN = make_sheer_curtain_mat()
M_ART_LANDSCAPE = make_image_mat("ArtLandscape", TEX_CUSTOM / "art_landscape.png", roughness=0.72)
M_ART_ABSTRACT = make_image_mat("ArtAbstract", TEX_CUSTOM / "art_abstract.png", roughness=0.72)
M_EXTERIOR = make_image_mat("ExteriorSky", TEX_CUSTOM / "exterior_skyline.jpg", roughness=1.0, emission_strength=1.55)

# ---------------------------------------------------------------------------
# Geometry & CC0 GLTF Asset Helpers
# ---------------------------------------------------------------------------
def set_smooth(obj):
    if obj and obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True


def add_box(name, x, y, z, sx, sy, sz, mat, bevel=0.0, subdiv=0, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, z), rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
    if subdiv > 0:
        sm = obj.modifiers.new("Subsurf", "SUBSURF")
        sm.levels = subdiv
        sm.render_levels = subdiv
        set_smooth(obj)
    obj.data.materials.append(mat)
    return obj


def add_cyl(name, x, y, z, r, h, mat, segs=36, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=r, depth=h, location=(x, y, z), rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    set_smooth(obj)
    obj.data.materials.append(mat)
    return obj


def add_sphere(name, x, y, z, r, mat, segs=24):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=16, radius=r, location=(x, y, z))
    obj = bpy.context.active_object
    obj.name = name
    set_smooth(obj)
    obj.data.materials.append(mat)
    return obj


def import_cc0_gltf(rel_path: str, loc, rot_z_deg=0.0, target_height=None):
    gltf_path = ASSETS / "models" / rel_path
    if not gltf_path.exists():
        return None
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(gltf_path))
    imported = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in imported if o.type == "MESH"]
    if not meshes:
        return None
    roots = [o for o in imported if o.parent is None]
    ctrl = bpy.data.objects.new(gltf_path.stem + "_ctrl", None)
    bpy.context.collection.objects.link(ctrl)
    for r in roots:
        r.parent = ctrl
    bpy.context.view_layer.update()
    pts = [m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box]
    min_x, max_x = min(p.x for p in pts), max(p.x for p in pts)
    min_y, max_y = min(p.y for p in pts), max(p.y for p in pts)
    min_z, max_z = min(p.z for p in pts), max(p.z for p in pts)
    cx, cy, h = (min_x + max_x) / 2, (min_y + max_y) / 2, max_z - min_z
    scale = (target_height / h) if (target_height and h > 1e-4) else 1.0
    for r in roots:
        r.location.x -= cx
        r.location.y -= cy
        r.location.z -= min_z
    ctrl.scale = (scale, scale, scale)
    ctrl.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    ctrl.location = loc
    bpy.context.view_layer.update()
    return ctrl


def add_pleated_curtain(name, x1, y1, x2, y2, z_bot=0.03, z_top=2.88, amp=0.055, waves=11):
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    nx, nz = max(32, waves * 5), 6
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    nx_dir, ny_dir = -dy / length, dx / length
    verts = []
    for iz in range(nz + 1):
        vz = z_bot + (z_top - z_bot) * (iz / nz)
        row = []
        for ix in range(nx + 1):
            u = ix / nx
            fold = math.sin(u * waves * 2.0 * math.pi) * amp * (0.7 + 0.35 * (1.0 - iz / nz))
            row.append(bm.verts.new((x1 + dx * u + nx_dir * fold, y1 + dy * u + ny_dir * fold, vz)))
        verts.append(row)
    for iz in range(nz):
        for ix in range(nx):
            bm.faces.new((verts[iz][ix], verts[iz][ix + 1], verts[iz + 1][ix + 1], verts[iz + 1][ix]))
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(obj)
    obj.data.materials.append(M_CURTAIN)


def add_framed_art(name, x, y, z, w, h, mat, along_x=True, flip=False):
    if along_x:
        add_box(f"{name}_fr", x, y, z, w + 0.045, 0.032, h + 0.045, M_BLACK_METAL, bevel=0.004)
        dy = 0.018 if not flip else -0.018
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(x, y + dy, z), rotation=(math.pi / 2, 0, math.pi if flip else 0))
    else:
        add_box(f"{name}_fr", x, y, z, 0.032, w + 0.045, h + 0.045, M_BLACK_METAL, bevel=0.004)
        dx = 0.018 if not flip else -0.018
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(x + dx, y, z), rotation=(math.pi / 2, 0, math.pi / 2 if not flip else -math.pi / 2))
    plane = bpy.context.active_object
    plane.name = f"{name}_canvas"
    plane.scale = (w, h, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    plane.data.materials.append(mat)


def add_light(name, ltype, x, y, z, energy, color=(1.0, 0.94, 0.86), size=1.5, size_y=None, rot=(0, 0, 0), angle=0.06):
    ld = bpy.data.lights.new(name=name, type=ltype)
    ld.energy = energy
    ld.color = color
    if ltype == "AREA":
        if size_y is not None:
            ld.shape = "RECTANGLE"
            ld.size = size
            ld.size_y = size_y
        else:
            ld.size = size
    elif ltype == "SUN":
        ld.angle = angle
    lo = bpy.data.objects.new(name=name, object_data=ld)
    bpy.context.collection.objects.link(lo)
    lo.location = (x, y, z)
    lo.rotation_euler = rot


def add_window_wall(prefix, x1, y1, x2, y2, h=2.95, sill=0.20, head=2.68, panes=3, curtains=True):
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    add_box(f"{prefix}_sill", cx, cy, sill / 2, length, 0.18, sill, M_WALL)
    add_box(f"{prefix}_head", cx, cy, head + (h - head) / 2, length, 0.18, h - head, M_WALL)
    add_box(f"{prefix}_cap", cx, cy, sill + 0.012, length, 0.21, 0.024, M_STONE_WHITE)
    for i in range(panes + 1):
        add_box(f"{prefix}_mul_{i}", x1 + dx * i / panes, cy, (sill + head) / 2, 0.045, 0.075, head - sill, M_BLACK_METAL)
    add_box(f"{prefix}_botbar", cx, cy, sill + 0.035, length, 0.075, 0.045, M_BLACK_METAL)
    add_box(f"{prefix}_topbar", cx, cy, head - 0.022, length, 0.075, 0.045, M_BLACK_METAL)
    if curtains:
        cw = min(1.05, length * 0.25)
        cy_in = cy + (0.19 if cy < 5.5 else -0.19)
        add_pleated_curtain(f"{prefix}_curtL", x1 + 0.05, cy_in, x1 + cw, cy_in, waves=9)
        add_pleated_curtain(f"{prefix}_curtR", x2 - cw, cy_in, x2 - 0.05, cy_in, waves=9)


def add_wall_seg(name, x1, y1, x2, y2, h=2.95, t=0.16, mat=M_WALL):
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if abs(x2 - x1) >= abs(y2 - y1):
        add_box(name, cx, cy, h / 2, abs(x2 - x1) + t, t, h, mat)
        add_box(f"{name}_sk", cx, cy, 0.035, abs(x2 - x1) + t + 0.01, t + 0.018, 0.07, M_WALNUT)
    else:
        add_box(name, cx, cy, h / 2, t, abs(y2 - y1) + t, h, mat)
        add_box(f"{name}_sk", cx, cy, 0.035, t + 0.018, abs(y2 - y1) + t + 0.01, 0.07, M_WALNUT)


def add_recessed_ceiling(prefix, x1, y1, x2, y2, h=2.95):
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, d = abs(x2 - x1), abs(y2 - y1)
    add_box(f"{prefix}_island", cx, cy, h - 0.06, max(0.4, w - 0.46), max(0.4, d - 0.46), 0.08, M_CEIL)
    add_box(f"{prefix}_ledN", cx, y2 - 0.22, h - 0.025, w - 0.44, 0.03, 0.02, M_LED_WARM)
    add_box(f"{prefix}_ledS", cx, y1 + 0.22, h - 0.025, w - 0.44, 0.03, 0.02, M_LED_WARM)
    add_box(f"{prefix}_ledW", x1 + 0.22, cy, h - 0.025, 0.03, d - 0.44, 0.02, M_LED_WARM)
    add_box(f"{prefix}_ledE", x2 - 0.22, cy, h - 0.025, 0.03, d - 0.44, 0.02, M_LED_WARM)


def add_plush_bed(prefix, cx, cy, facing="west", width=1.80, length=2.05, throw_mat=M_CARAMEL, hb_mat=M_OAK_CAB):
    sx, sy = (length, width) if facing in ("west", "east") else (width, length)
    sign = 1 if facing in ("south", "west") else -1
    add_box(f"{prefix}_base", cx, cy, 0.17, sx + 0.10, sy + 0.10, 0.26, M_SOFA_CREAM, bevel=0.04)
    add_box(f"{prefix}_matt", cx, cy, 0.40, sx, sy, 0.22, M_BED_LINEN, bevel=0.05, subdiv=1)
    if facing in ("west", "east"):
        add_box(f"{prefix}_throw", cx - sign * sx * 0.25, cy, 0.43, sx * 0.44, sy + 0.05, 0.20, throw_mat, bevel=0.04, subdiv=1)
        hx = cx + sign * (sx / 2 + 0.08)
        add_box(f"{prefix}_panel", hx + sign * 0.03, cy, 0.62, 0.05, sy + 1.15, 1.18, hb_mat, bevel=0.01)
        add_box(f"{prefix}_hbcush", hx - sign * 0.04, cy, 0.66, 0.12, sy + 0.04, 0.62, M_SOFA_CREAM, bevel=0.04, subdiv=1)
        px = cx + sign * (sx / 2 - 0.28)
        for side in (-1, 1):
            add_box(f"{prefix}_pil_{side}", px, cy + side * sy * 0.23, 0.61, 0.22, sy * 0.39, 0.34, M_BED_LINEN, bevel=0.06, subdiv=1, rot=(0, sign * 0.38, 0))
            add_box(f"{prefix}_apil_{side}", px - sign * 0.16, cy + side * sy * 0.20, 0.57, 0.16, sy * 0.25, 0.24, throw_mat, bevel=0.05, subdiv=1, rot=(0, sign * 0.45, 0))
            ty = cy + side * (sy / 2 + 0.36)
            add_box(f"{prefix}_nt_{side}", px, ty, 0.25, 0.44, 0.48, 0.46, M_OAK_CAB, bevel=0.015)
            add_cyl(f"{prefix}_cord_{side}", px, ty, 2.08, 0.005, 1.72, M_BLACK_METAL, segs=8)
            add_sphere(f"{prefix}_globe_{side}", px, ty, 1.18, 0.105, M_GLOBE_LAMP)
            add_light(f"{prefix}_pl_{side}", "POINT", px, ty, 1.12, energy=18, color=(1.0, 0.86, 0.66), size=0.14)


# ---------------------------------------------------------------------------
# Build 1:1 和熙 143㎡A Architecture (17.50m x 11.65m)
# ---------------------------------------------------------------------------
H = 2.95

# Exterior misty sunlit skyline outside South & North windows
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(8.75, -7.2, 3.0), rotation=(math.pi / 2, 0, 0))
sky_s = bpy.context.active_object
sky_s.scale = (34.0, 14.0, 1.0)
bpy.ops.object.transform_apply(scale=True)
sky_s.data.materials.append(M_EXTERIOR)

bpy.ops.mesh.primitive_plane_add(size=1.0, location=(8.75, 19.0, 3.0), rotation=(math.pi / 2, 0, math.pi))
sky_n = bpy.context.active_object
sky_n.scale = (34.0, 14.0, 1.0)
bpy.ops.object.transform_apply(scale=True)
sky_n.data.materials.append(M_EXTERIOR)

# Floors & Ceilings
add_box("MainFloor", 8.75, 5.825, -0.05, 18.0, 12.0, 0.10, M_FLOOR_OAK)
add_box("MainCeiling", 8.75, 5.825, H + 0.06, 18.0, 12.0, 0.12, M_CEIL)
add_box("KitchenTile", 7.45, 10.27, 0.005, 3.90, 2.75, 0.01, M_TILE_FLOOR)
add_box("BalconyTile", 12.20, 0.70, 0.005, 3.00, 1.40, 0.01, M_TILE_FLOOR)
add_box("MasterBathTile", 16.55, 8.15, 0.005, 1.90, 3.50, 0.01, M_TILE_FLOOR)

# Walls & Windows
add_wall_seg("W_S_bath", 0.0, 0.0, 1.8, 0.0, H)
add_window_wall("Win_SW_Bed", 1.8, 0.0, 5.3, 0.0, H, sill=0.35, panes=3)
add_window_wall("Win_Living", 5.3, 0.0, 10.7, 0.0, H, sill=0.14, panes=4)
add_window_wall("Win_Balcony", 10.7, 0.0, 13.7, 0.0, H, sill=0.14, panes=3)
add_window_wall("Win_Master", 13.7, 0.0, 17.5, 0.0, H, sill=0.20, panes=3)
add_wall_seg("W_West_Lower", 0.0, 0.0, 0.0, 4.4, H)
add_wall_seg("W_West_Foyer", 3.7, 4.4, 3.7, 8.9, H)
add_wall_seg("W_East", 17.5, 0.0, 17.5, 9.9, H)
add_window_wall("Win_Kitchen", 5.5, 11.65, 9.4, 11.65, H, sill=0.92, panes=3, curtains=False)
add_wall_seg("W_Kit_W", 5.5, 8.9, 5.5, 11.65, H)
add_wall_seg("W_Kit_E", 9.4, 8.9, 9.4, 11.65, H)
add_wall_seg("W_N_mid", 9.4, 9.9, 12.5, 9.9, H)
add_window_wall("Win_NBed", 12.5, 9.9, 15.6, 9.9, H, sill=0.35, panes=3)
add_window_wall("Win_MBath", 15.6, 9.9, 17.5, 9.9, H, sill=1.05, panes=2, curtains=False)
add_wall_seg("W_SW_Bath", 1.8, 0.0, 1.8, 4.4, H)
add_wall_seg("W_SW_North", 0.0, 4.4, 5.3, 4.4, H)
add_wall_seg("W_Living_W", 5.3, 0.0, 5.3, 4.4, H)
add_wall_seg("W_Living_E", 10.7, 1.4, 10.7, 4.6, H)
add_wall_seg("W_SBed_N", 10.7, 4.6, 13.7, 4.6, H)
add_window_wall("Win_SBed_Balc", 10.7, 1.4, 13.7, 1.4, H, sill=0.08, panes=3, curtains=True)
add_wall_seg("W_Master_W", 13.7, 0.0, 13.7, 5.1, H)
add_wall_seg("W_Master_N", 13.7, 6.4, 15.6, 6.4, H)
add_wall_seg("W_MBath_W", 15.6, 6.4, 15.6, 9.9, H, mat=M_TILE_FLOOR)
add_wall_seg("W_NBed_W", 12.5, 6.4, 12.5, 9.9, H)
add_wall_seg("W_NBed_S", 12.5, 6.4, 13.7, 6.4, H)
add_wall_seg("W_PubBath_W", 10.7, 6.4, 10.7, 9.9, H)
add_wall_seg("W_PubBath_S", 10.7, 6.4, 12.5, 6.4, H)

# ---------------- ROOM 1: U-SHAPED KITCHEN ----------------
for i in range(6):
    add_box(f"Kit_DoorN_{i}", 5.90 + i * 0.61, 11.24, 0.43, 0.59, 0.62, 0.84, M_OAK_CAB, bevel=0.008)
add_box("Kit_Top_N", 7.45, 11.24, 0.875, 3.74, 0.66, 0.04, M_STONE_WHITE, bevel=0.005)
for i in range(3):
    add_box(f"Kit_DoorE_{i}", 9.02, 9.40 + i * 0.58, 0.43, 0.62, 0.56, 0.84, M_OAK_CAB, bevel=0.008)
add_box("Kit_Top_E", 9.02, 10.00, 0.875, 0.66, 1.84, 0.04, M_STONE_WHITE, bevel=0.005)
add_box("Kit_Cab_W", 5.88, 10.45, 0.43, 0.62, 1.12, 0.84, M_OAK_CAB, bevel=0.008)
add_box("Kit_Top_W", 5.88, 10.45, 0.875, 0.66, 1.15, 0.04, M_STONE_WHITE, bevel=0.005)
add_box("Kit_Up_E", 9.14, 10.05, 2.22, 0.36, 1.72, 0.82, M_CEIL, bevel=0.008)
add_box("Kit_Hood", 9.04, 10.05, 1.66, 0.48, 0.84, 0.12, M_BLACK_METAL, bevel=0.006)
add_box("Kit_Stove", 9.00, 10.05, 0.902, 0.48, 0.74, 0.015, M_BLACK_METAL, bevel=0.004)
add_box("Kit_Sink", 7.45, 11.22, 0.892, 0.76, 0.44, 0.02, M_BLACK_METAL, bevel=0.006)
add_cyl("Kit_Faucet_Stem", 7.45, 11.48, 1.04, 0.014, 0.30, M_CHROME)
add_cyl("Kit_Faucet_Arm", 7.45, 11.38, 1.18, 0.012, 0.20, M_CHROME, rot=(math.pi / 2, 0, 0))
import_cc0_gltf("ceramic_vase_02/ceramic_vase_02_2k.gltf", (6.02, 10.88, 0.895), rot_z_deg=25, target_height=0.26)
add_box("Kit_Fridge", 5.95, 9.35, 1.02, 0.72, 0.84, 2.04, M_FRIDGE, bevel=0.018)
add_recessed_ceiling("Cove_Kit", 5.65, 9.05, 9.25, 11.50)

# ---------------- ROOM 2 & 3: LIVING & DINING ROOM ----------------
for i in range(16):
    add_box(f"Liv_Slat_{i}", 5.40, 0.88 + i * 0.21, 1.48, 0.035, 0.055, 2.86, M_OAK_CAB, bevel=0.004)
add_framed_art("Art_Living", 5.43, 2.55, 1.68, 1.62, 0.96, M_ART_LANDSCAPE, along_x=False, flip=False)

# Modern Minimalist Cream Bouclé Sofa (real PBR cotton/bouclé normal map)
add_box("Sofa_Plinth", 6.18, 2.55, 0.11, 0.92, 2.94, 0.16, M_WALNUT, bevel=0.015)
for i in range(3):
    cy_s = 1.62 + i * 0.93
    add_box(f"Sofa_Seat_{i}", 6.22, cy_s, 0.30, 0.92, 0.90, 0.22, M_SOFA_CREAM, bevel=0.05, subdiv=1)
    add_box(f"Sofa_Back_{i}", 5.82, cy_s, 0.64, 0.24, 0.88, 0.46, M_SOFA_CREAM, bevel=0.06, subdiv=1, rot=(0, -0.14, 0))
add_box("Sofa_ArmS", 6.18, 1.08, 0.44, 0.96, 0.18, 0.48, M_SOFA_CREAM, bevel=0.04, subdiv=1)
add_box("Sofa_ArmN", 6.18, 4.02, 0.44, 0.96, 0.18, 0.48, M_SOFA_CREAM, bevel=0.04, subdiv=1)
add_box("Sofa_Pil1", 6.02, 1.42, 0.56, 0.15, 0.44, 0.40, M_TERRACOTTA, bevel=0.05, subdiv=1, rot=(0.12, -0.22, 0.25))
add_box("Sofa_Pil2", 6.02, 3.68, 0.56, 0.15, 0.44, 0.40, M_SAGE_FABRIC, bevel=0.05, subdiv=1, rot=(-0.10, -0.20, -0.20))

add_box("Liv_Rug", 7.68, 2.55, 0.010, 2.95, 3.55, 0.02, M_RUG, bevel=0.008)
add_cyl("Coffee_Top", 7.65, 2.55, 0.36, 0.64, 0.055, M_TRAVERTINE, segs=48)
add_cyl("Coffee_Base", 7.65, 2.55, 0.18, 0.36, 0.34, M_TRAVERTINE, segs=36)
add_box("Coffee_Book1", 7.42, 2.72, 0.40, 0.28, 0.22, 0.032, M_BOOK1, bevel=0.004, rot=(0, 0, 0.18))
add_box("Coffee_Book2", 7.44, 2.70, 0.428, 0.24, 0.18, 0.024, M_BOOK2, bevel=0.004, rot=(0, 0, 0.05))
import_cc0_gltf("ceramic_vase_01/ceramic_vase_01_2k.gltf", (7.80, 2.40, 0.388), rot_z_deg=20, target_height=0.25)

# Sculptural Terracotta Accent Lounge Chair
add_cyl("Chair_Seat", 7.98, 1.12, 0.34, 0.41, 0.18, M_TERRACOTTA, segs=32)
add_box("Chair_Back", 7.98, 0.78, 0.64, 0.76, 0.18, 0.46, M_TERRACOTTA, bevel=0.06, subdiv=1, rot=(-0.18, 0, 0))
for lx in (-0.24, 0.24):
    for ly in (-0.24, 0.24):
        add_cyl(f"Chair_Leg_{lx}_{ly}", 7.98 + lx, 1.12 + ly, 0.13, 0.020, 0.26, M_WALNUT, segs=12)

add_box("TV_Console", 10.34, 2.75, 0.30, 0.44, 2.68, 0.34, M_WALNUT, bevel=0.012)
add_box("TV_Top", 10.34, 2.75, 0.48, 0.46, 2.70, 0.025, M_STONE_WHITE, bevel=0.004)
add_box("TV_Screen", 10.56, 2.75, 1.32, 0.035, 1.68, 0.95, M_BLACK_METAL, bevel=0.005)
# REAL High-Poly CC0 Botanical Plants in Living Room!
import_cc0_gltf("potted_plant_01/potted_plant_01_2k.gltf", (5.92, 0.72, 0.0), rot_z_deg=-25, target_height=1.22)
import_cc0_gltf("calathea_orbifolia_01/calathea_orbifolia_01_2k.gltf", (9.85, 0.88, 0.0), rot_z_deg=30, target_height=0.95)

# Dining Table + Chairs + CC0 Ceramic Vase + Sideboard
add_box("Dining_Top", 7.80, 6.70, 0.75, 2.00, 1.00, 0.045, M_STONE_WHITE, bevel=0.012)
add_cyl("Dining_Ped1", 7.22, 6.70, 0.37, 0.16, 0.72, M_WALNUT, segs=28)
add_cyl("Dining_Ped2", 8.38, 6.70, 0.37, 0.16, 0.72, M_WALNUT, segs=28)
import_cc0_gltf("ceramic_vase_03/ceramic_vase_03_2k.gltf", (7.80, 6.70, 0.775), rot_z_deg=0, target_height=0.28)
for cx_ch in (7.12, 7.80, 8.48):
    for sy_ch in (5.98, 7.42):
        add_box(f"DChair_{cx_ch}_{sy_ch}", cx_ch, sy_ch, 0.45, 0.45, 0.44, 0.065, M_SOFA_CREAM, bevel=0.02, subdiv=1)
        back_y = sy_ch - 0.19 if sy_ch < 6.7 else sy_ch + 0.19
        add_box(f"DChairB_{cx_ch}_{sy_ch}", cx_ch, back_y, 0.72, 0.44, 0.055, 0.42, M_OAK_CAB, bevel=0.018, subdiv=1)
        for lx in (-0.17, 0.17):
            for ly in (-0.17, 0.17):
                add_cyl(f"DChairL_{cx_ch}_{sy_ch}_{lx}_{ly}", cx_ch + lx, sy_ch + ly, 0.21, 0.014, 0.42, M_WALNUT, segs=10)
add_box("Sideboard", 10.32, 7.20, 0.45, 0.46, 2.15, 0.88, M_OAK_CAB, bevel=0.012)
add_box("Sideboard_Top", 10.32, 7.20, 0.905, 0.48, 2.17, 0.03, M_STONE_WHITE, bevel=0.005)
add_framed_art("Art_Dining", 10.58, 7.20, 1.68, 1.30, 0.82, M_ART_LANDSCAPE, along_x=False, flip=True)
add_recessed_ceiling("Cove_Living", 5.55, 0.30, 10.45, 8.60)

# ---------------- ROOM 4: UTILITY BALCONY ----------------
add_box("Balc_Cab", 13.28, 0.70, 0.44, 0.60, 1.14, 0.86, M_OAK_CAB, bevel=0.01)
add_box("Balc_Top", 13.28, 0.70, 0.89, 0.62, 1.16, 0.035, M_STONE_WHITE, bevel=0.005)
add_box("Balc_Upper", 13.38, 0.70, 2.22, 0.36, 1.14, 0.84, M_CEIL, bevel=0.008)
add_cyl("Balc_Faucet", 13.46, 0.70, 1.04, 0.014, 0.26, M_CHROME)
import_cc0_gltf("potted_plant_02/potted_plant_02_2k.gltf", (12.60, 0.42, 0.0), rot_z_deg=15, target_height=0.82)

# ---------------- ROOM 5: SW BEDROOM SUITE ----------------
add_plush_bed("SWBed", 3.45, 2.45, facing="west", width=1.68, length=2.02, throw_mat=M_CARAMEL, hb_mat=M_OAK_CAB)
add_box("SW_Desk", 2.18, 2.45, 0.74, 0.54, 1.38, 0.038, M_OAK_CAB, bevel=0.008)
add_box("SW_DeskLeg1", 2.18, 1.80, 0.36, 0.50, 0.04, 0.72, M_WALNUT)
add_box("SW_DeskLeg2", 2.18, 3.10, 0.36, 0.50, 0.04, 0.72, M_WALNUT)
add_box("SW_Wardrobe", 3.55, 4.02, 1.45, 2.30, 0.58, 2.90, M_CEIL, bevel=0.008)
add_framed_art("Art_SW", 5.18, 2.45, 1.76, 1.35, 0.84, M_ART_LANDSCAPE, along_x=False, flip=True)
add_recessed_ceiling("Cove_SW", 2.0, 0.25, 5.1, 4.2)

# ---------------- ROOM 6: NORTH BEDROOM ----------------
add_box("NBed_SageAccent", 15.48, 8.15, 1.48, 0.035, 3.30, 2.90, M_SAGE_WALL)
add_plush_bed("NBed", 14.15, 8.15, facing="west", width=1.62, length=1.98, throw_mat=M_SAGE_FABRIC, hb_mat=M_SAGE_FABRIC)
add_box("NBed_Ward", 14.05, 6.72, 1.45, 2.20, 0.56, 2.90, M_CEIL, bevel=0.008)
add_framed_art("Art_NBed", 15.42, 8.15, 1.78, 1.28, 0.80, M_ART_LANDSCAPE, along_x=False, flip=True)
import_cc0_gltf("potted_plant_01/potted_plant_01_2k.gltf", (13.08, 9.25, 0.0), rot_z_deg=40, target_height=1.05)
add_recessed_ceiling("Cove_NBed", 12.7, 6.6, 15.4, 9.7)

# ---------------- ROOM 7: MASTER SUITE ----------------
add_plush_bed("MBed", 15.35, 2.75, facing="east", width=1.95, length=2.10, throw_mat=M_CARAMEL, hb_mat=M_WALNUT)
add_box("Master_Ward", 17.12, 3.45, 1.45, 0.62, 3.80, 2.90, M_OAK_CAB, bevel=0.01)
add_box("Master_Vanity", 15.55, 0.65, 0.74, 1.48, 0.48, 0.038, M_OAK_CAB, bevel=0.008)
add_box("Master_VanLeg1", 14.86, 0.65, 0.36, 0.04, 0.44, 0.72, M_WALNUT)
add_box("Master_VanLeg2", 16.24, 0.65, 0.36, 0.04, 0.44, 0.72, M_WALNUT)
add_framed_art("Art_Master1", 13.84, 2.32, 1.78, 0.64, 0.82, M_ART_ABSTRACT, along_x=False, flip=False)
add_framed_art("Art_Master2", 13.84, 3.16, 1.78, 0.64, 0.82, M_ART_ABSTRACT, along_x=False, flip=False)
import_cc0_gltf("potted_plant_01/potted_plant_01_2k.gltf", (14.28, 0.76, 0.0), rot_z_deg=15, target_height=1.28)
add_recessed_ceiling("Cove_Master", 13.9, 0.25, 17.3, 6.2)

# ---------------- ROOM 8: MASTER BATHROOM ----------------
add_box("MB_Vanity", 17.12, 7.65, 0.62, 0.55, 1.38, 0.42, M_WALNUT, bevel=0.012)
add_box("MB_Counter", 17.12, 7.65, 0.85, 0.58, 1.42, 0.038, M_STONE_WHITE, bevel=0.006)
add_cyl("MB_Basin", 17.08, 7.65, 0.94, 0.22, 0.14, M_PORCELAIN, segs=36)
add_cyl("MB_Tap", 17.32, 7.65, 1.00, 0.014, 0.24, M_CHROME)
add_box("MB_Mirror", 17.38, 7.65, 1.66, 0.025, 1.24, 0.96, M_MIRROR)
add_box("MB_MirrorLED", 17.40, 7.65, 1.66, 0.018, 1.30, 1.04, M_LED_WARM)
add_box("MB_ToiletTank", 17.25, 8.65, 0.58, 0.22, 0.42, 0.48, M_PORCELAIN, bevel=0.035, subdiv=1)
add_cyl("MB_ToiletBowl", 16.95, 8.65, 0.36, 0.20, 0.38, M_PORCELAIN, segs=32)
add_box("MB_ShowerGlass", 16.55, 9.02, 1.15, 1.75, 0.016, 2.25, M_GLASS)
add_box("MB_ShowerFrame", 16.55, 9.02, 2.28, 1.78, 0.04, 0.035, M_BLACK_METAL)
add_cyl("MB_ShowerPipe", 17.32, 9.45, 1.65, 0.014, 1.35, M_CHROME)
add_cyl("MB_ShowerHead", 17.15, 9.45, 2.28, 0.13, 0.02, M_CHROME)
add_recessed_ceiling("Cove_MBath", 15.75, 6.55, 17.35, 9.75)

# ---------------- ARCHITECTURAL LIGHTING ----------------
add_light("Sun_Golden", "SUN", 8.0, -5.0, 12.0, energy=4.8, color=(1.0, 0.93, 0.80), rot=(math.radians(54), math.radians(-16), math.radians(20)), angle=math.radians(3.2))
add_light("WinFill_Liv", "AREA", 8.0, -0.5, 1.5, energy=190, color=(0.88, 0.94, 1.0), size=4.8, size_y=2.2, rot=(math.radians(90), 0, 0))
add_light("WinFill_SW", "AREA", 3.55, -0.5, 1.5, energy=115, color=(0.88, 0.94, 1.0), size=3.0, size_y=2.0, rot=(math.radians(90), 0, 0))
add_light("WinFill_Master", "AREA", 15.6, -0.5, 1.5, energy=145, color=(0.88, 0.94, 1.0), size=3.4, size_y=2.1, rot=(math.radians(90), 0, 0))
add_light("WinFill_Kit", "AREA", 7.45, 12.1, 1.8, energy=125, color=(0.88, 0.94, 1.0), size=3.4, size_y=1.6, rot=(math.radians(-90), 0, 0))
add_light("WinFill_NBed", "AREA", 14.05, 10.4, 1.5, energy=125, color=(0.88, 0.94, 1.0), size=2.8, size_y=2.0, rot=(math.radians(-90), 0, 0))
for name, lx, ly, lz, en, sz in [
    ("Fill_Kit", 7.45, 10.25, 2.75, 42, 2.0),
    ("Fill_Liv", 7.80, 2.65, 2.75, 56, 3.0),
    ("Fill_Din", 8.00, 6.70, 2.75, 65, 2.8),
    ("Fill_Balc", 12.20, 0.70, 2.75, 36, 1.6),
    ("Fill_SW", 3.55, 2.20, 2.75, 45, 2.2),
    ("Fill_NBed", 14.05, 8.15, 2.75, 45, 2.2),
    ("Fill_Master", 15.55, 3.10, 2.75, 52, 2.6),
    ("Fill_MBath", 16.55, 8.15, 2.75, 55, 1.6),
]:
    add_light(name, "AREA", lx, ly, lz, energy=en, color=(1.0, 0.91, 0.78), size=sz)

# ---------------------------------------------------------------------------
# Edinburgh-Style Roll-Free DoF Camera Driven by HEXI_TAKES
# ---------------------------------------------------------------------------
cam_data = bpy.data.cameras.new("ProWalkCam")
cam_data.sensor_width = 36.0
cam_data.dof.use_dof = True
cam_obj = bpy.data.objects.new("ProWalkCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj


def apply_take(take, t: float):
    pos, tgt, mm, fstop, f_dist, trim = take.evaluate(t)
    cam_obj.location = Vector(pos)
    cam_obj.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = mm
    cam_data.dof.aperture_fstop = fstop
    cam_data.dof.focus_distance = f_dist
    scene.view_settings.exposure = BASE_EXPOSURE + trim


if PREVIEW_ONLY:
    prev_dir = OUT_DIR / "_preview"
    prev_dir.mkdir(parents=True, exist_ok=True)
    for take in HEXI_TAKES:
        if take.shot_id in ("01_kitchen", "02_living", "07_master_suite", "08_master_bath"):
            t0 = time.time()
            apply_take(take, 0.5)
            out_p = prev_dir / f"{take.shot_id}.jpg"
            scene.render.filepath = str(out_p)
            bpy.ops.render.render(write_still=True)
            print(f"Proof {take.shot_id} rendered in {time.time() - t0:.2f}s -> {out_p}", flush=True)
else:
    t_all = time.time()
    for take in HEXI_TAKES:
        shot_dir = OUT_DIR / take.shot_id
        shot_dir.mkdir(parents=True, exist_ok=True)
        t_shot = time.time()
        for f in range(take.frames):
            t = f / max(1, take.frames - 1)
            apply_take(take, t)
            scene.render.filepath = str(shot_dir / f"frame_{f:04d}.jpg")
            bpy.ops.render.render(write_still=True)
        print(f"Rendered Pro {take.shot_id} ({take.frames} frames) in {time.time() - t_shot:.1f}s", flush=True)
    print(f"ALL PRO CYCLES SHOTS DONE in {time.time() - t_all:.1f}s", flush=True)
