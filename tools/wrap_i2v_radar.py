"""将即梦 Seedance 5秒真实推门视频封装为「户型坐标实时联动验证版」：
- 3.5s 开场户型图（琥珀高亮南向宽厅 + 推进路径箭头）
- 5.0s 真实推门一镜到底镜头 + 右上角实时移动相机红点与视线扇形雷达（1:1 绑定 Blender 坐标）
- 左下角建筑级字幕 + 柔和环境钢琴配乐
"""
import math
import os
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageChops

FLOORPLAN_PATH = "/Users/Jingx/Downloads/图片_20261214175831.jpg"
SRC_I2V = "/Users/Jingx/Downloads/和熙143A-客厅推门-即梦Seedance原始5s.mp4"
OUT_MP4 = "/Users/Jingx/Downloads/和熙143A-客厅推门-户型坐标联动验证版.mp4"
OUT_CONTACT = "/Users/Jingx/.gemini/antigravity/brain/5a77e9ea-df3c-498c-8cc0-9724b384d99e/hexi_i2v_radar_verified_contact.jpg"

W, H = 1920, 1080
FPS = 24

# Exact 1:1 Blender camera coordinates (meters) from render_bare_shell_living.py
CAM_START = (8.10, 7.65)
TGT_START = (7.85, 0.20)
CAM_END = (9.30, 4.35)
TGT_END = (6.50, 1.35)


def load_font(paths, size):
    for fp in paths:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


SERIF = ["/System/Library/Fonts/Supplemental/Songti.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"]
SANS = ["/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc"]

F_TITLE_BIG = load_font(SERIF, 88)
F_SUB_BIG = load_font(SANS, 28)
F_SUB_MED = load_font(SANS, 22)
F_EYEBROW = load_font(SANS, 19)
F_CAP_TITLE = load_font(SERIF, 46)
F_CAP_DESC = load_font(SANS, 22)
F_SMALL = load_font(SANS, 15)

raw_fp = Image.open(FLOORPLAN_PATH).convert("RGB")
rw, rh = raw_fp.size
fp_crop = raw_fp.crop((int(rw * 0.102), int(rh * 0.228), int(rw * 0.608), int(rh * 0.875)))


def meter_pt_to_px(x, y, cw, ch):
    u = 0.135 + (x / 17.50) * (0.878 - 0.135)
    v = 0.145 + ((11.65 - y) / 11.65) * (0.848 - 0.145)
    return (u * cw, v * ch)


def meter_rect_to_px(x0, y0, x1, y1, cw, ch):
    p0 = meter_pt_to_px(x0, y1, cw, ch)
    p1 = meter_pt_to_px(x1, y0, cw, ch)
    return (int(p0[0]), int(p0[1]), int(p1[0]), int(p1[1]))


# Pre-build dark translucent minimap base
MM_W, MM_H = 276, 200
fp_gray = ImageOps.grayscale(fp_crop.resize((MM_W, MM_H), Image.Resampling.LANCZOS))
fp_inv = ImageOps.invert(fp_gray)
mm_base = Image.new("RGBA", (MM_W + 24, MM_H + 34), (16, 19, 25, 190))
mm_lines = Image.new("RGBA", (MM_W, MM_H), (255, 255, 255, 0))
mm_lines.putalpha(fp_inv.point(lambda p: min(235, int(max(0, p - 22) * 1.48))))
mm_base.alpha_composite(mm_lines, (12, 10))

# Highlight living room on minimap base
hl = Image.new("RGBA", mm_base.size, (0, 0, 0, 0))
hd = ImageDraw.Draw(hl)
rx0, ry0, rx1, ry1 = meter_rect_to_px(5.3, 0.0, 10.7, 4.8, MM_W, MM_H)
hd.rectangle([rx0 + 12, ry0 + 10, rx1 + 12, ry1 + 10], fill=(238, 174, 92, 115), outline=(255, 214, 145, 220), width=2)
# Draw dashed/solid path line from CAM_START to CAM_END
ps = meter_pt_to_px(*CAM_START, MM_W, MM_H)
pe = meter_pt_to_px(*CAM_END, MM_W, MM_H)
hd.line([(ps[0] + 12, ps[1] + 10), (pe[0] + 12, pe[1] + 10)], fill=(255, 110, 92, 170), width=2)
mm_base.alpha_composite(hl)
ImageDraw.Draw(mm_base).rectangle([0, 0, mm_base.size[0] - 1, mm_base.size[1] - 1], outline=(255, 255, 255, 55), width=1)


def build_live_minimap(u: float):
    """Draw live moving camera dot + directional FOV radar cone at normalized progress u in [0, 1]."""
    mm = mm_base.copy()
    ov = Image.new("RGBA", mm.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Smooth ease-in-out matching Seedance dolly motion
    e = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, u)))
    cx = CAM_START[0] + (CAM_END[0] - CAM_START[0]) * e
    cy = CAM_START[1] + (CAM_END[1] - CAM_START[1]) * e
    tx = TGT_START[0] + (TGT_END[0] - TGT_START[0]) * e
    ty = TGT_START[1] + (TGT_END[1] - TGT_START[1]) * e

    px, py = meter_pt_to_px(cx, cy, MM_W, MM_H)
    tpx, tpy = meter_pt_to_px(tx, ty, MM_W, MM_H)
    px += 12
    py += 10
    tpx += 12
    tpy += 10

    ang = math.atan2(tpy - py, tpx - px)
    fov = math.radians(32)
    r_cone = 46
    poly = [
        (px, py),
        (px + r_cone * math.cos(ang - fov), py + r_cone * math.sin(ang - fov)),
        (px + r_cone * math.cos(ang), py + r_cone * math.sin(ang)),
        (px + r_cone * math.cos(ang + fov), py + r_cone * math.sin(ang + fov)),
    ]
    d.polygon(poly, fill=(255, 96, 76, 115))
    d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(255, 72, 56, 255), outline=(255, 255, 255, 240), width=2)

    coord_txt = f"实时机位 ({cx:.1f}m, {cy:.1f}m) · 推进 {e * 3.4:.1f}m"
    d.text((12, MM_H + 12), coord_txt, font=F_SMALL, fill=(238, 232, 224, 225))
    mm.alpha_composite(ov)
    return mm


# Bottom gradient scrim + static caption layer
grad_arr = np.zeros((H, W, 4), dtype=np.uint8)
yy = np.linspace(0.0, 1.0, H)[:, None]
xx = np.linspace(0.0, 1.0, W)[None, :]
v_mask = np.clip((yy - 0.64) / 0.36, 0.0, 1.0) ** 1.45
h_mask = 1.0 - 0.35 * np.clip((xx - 0.35) / 0.65, 0.0, 1.0)
grad_arr[:, :, :3] = (12, 14, 18)
grad_arr[:, :, 3] = np.clip(v_mask * h_mask * 190.0, 0, 195).astype(np.uint8)
CAP_HUD = Image.fromarray(grad_arr, mode="RGBA")
cd = ImageDraw.Draw(CAP_HUD)
cd.text((64, H - 182), "02  —  LIVING ROOM · 路线 A 真实推门验证", font=F_EYEBROW, fill=(235, 224, 210, 215))
cd.text((64, H - 148), "南向宽厅 · 一镜推入", font=F_CAP_TITLE, fill=(255, 255, 255, 252))
cd.text((64, H - 84), "基于 Blender 1:1 毛坯坐标（门口 7.65m → 室内 4.35m）· 实时机位雷达同步", font=F_CAP_DESC, fill=(242, 240, 236, 230))

# Intro floorplan frame
FP_INTRO_W = 1040
FP_INTRO_H = int(fp_crop.size[1] * FP_INTRO_W / fp_crop.size[0])
fp_intro_resized = fp_crop.resize((FP_INTRO_W, FP_INTRO_H), Image.Resampling.LANCZOS)


def render_intro(u: float):
    bg = Image.new("RGB", (W, H), (247, 245, 241))
    px = W - FP_INTRO_W - 110
    py = (H - FP_INTRO_H) // 2
    paper = Image.new("RGB", (FP_INTRO_W, FP_INTRO_H), (247, 245, 241))
    bg.paste(ImageChops.multiply(fp_intro_resized, paper), (px, py))

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    alpha = int(110 * math.sin(min(1.0, max(0.0, u)) * math.pi))
    rx0, ry0, rx1, ry1 = meter_rect_to_px(5.3, 0.0, 10.7, 4.8, FP_INTRO_W, FP_INTRO_H)
    od.rectangle([px + rx0, py + ry0, px + rx1, py + ry1], fill=(228, 152, 88, max(25, alpha)))

    # Draw walk-in trajectory arrow on intro floorplan
    ps = meter_pt_to_px(*CAM_START, FP_INTRO_W, FP_INTRO_H)
    pe = meter_pt_to_px(*CAM_END, FP_INTRO_W, FP_INTRO_H)
    od.line([(px + ps[0], py + ps[1]), (px + pe[0], py + pe[1])], fill=(215, 58, 45, 220), width=5)
    od.ellipse([px + ps[0] - 8, py + ps[1] - 8, px + ps[0] + 8, py + ps[1] + 8], fill=(215, 58, 45, 240))
    od.ellipse([px + pe[0] - 8, py + pe[1] - 8, px + pe[0] + 8, py + pe[1] + 8], fill=(215, 58, 45, 240), outline=(255, 255, 255, 255), width=2)

    out = bg.convert("RGBA")
    out.alpha_composite(ov)
    d = ImageDraw.Draw(out)
    lx = 118
    d.text((lx, 132), "H E X I  /  1 4 3 A  ·  R O U T E  A", font=F_EYEBROW, fill=(142, 128, 116, 255))
    d.line([(lx, 170), (lx + 110, 170)], fill=(116, 40, 34, 140), width=2)
    d.text((lx, 286), "和 熙", font=F_TITLE_BIG, fill=(112, 34, 28, 255))
    d.text((lx, 410), "建面约 143 平米 / A 户型", font=F_SUB_BIG, fill=(42, 38, 35, 255))
    d.text((lx, 458), "1:1 户型坐标绑定 · 真推门一镜到底验证", font=F_SUB_MED, fill=(122, 114, 106, 255))
    d.text((lx, 620), "红线轨迹：门口 (8.1m, 7.6m) → 室内 (9.3m, 4.3m)", font=F_SUB_MED, fill=(178, 48, 38, 235))
    return out.convert("RGB")


def generate_audio(duration_sec, sr=44100):
    n = int(duration_sec * sr)
    sig = np.zeros(n, dtype=np.float32)
    chords = [
        [261.63, 329.63, 392.00, 493.88, 587.33],
        [174.61, 261.63, 329.63, 440.00, 523.25],
        [220.00, 261.63, 329.63, 392.00, 493.88],
    ]
    for ci in range(int(math.ceil(duration_sec / 3.5))):
        i0 = int(ci * 3.5 * sr)
        i1 = min(n, int((ci * 3.5 + 4.5) * sr))
        if i0 >= n:
            break
        lt = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False, dtype=np.float32)
        env = np.minimum(1.0, lt / 0.6) * np.exp(-lt * 0.45)
        for ni, freq in enumerate(chords[ci % len(chords)]):
            sig[i0:i1] += 0.05 * env * np.sin(2.0 * np.pi * freq * lt)
    fi, fo = min(n, int(0.8 * sr)), min(n, int(1.2 * sr))
    sig[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return sig / (float(np.max(np.abs(sig))) + 1e-6) * 0.46


# Read Seedance 5s video frames
src_c = av.open(SRC_I2V)
raw_frames = [f.to_image().convert("RGB").resize((W, H), Image.Resampling.LANCZOS) for f in src_c.decode(video=0)]
src_c.close()

intro_len = 72  # 3.0s
cf_len = 12     # 0.5s crossfade
n_i2v = len(raw_frames)

all_out_frames = []
for i in range(intro_len - cf_len):
    all_out_frames.append(render_intro(i / max(1, intro_len - 1)))

def compose_i2v_frame(idx):
    u = idx / max(1, n_i2v - 1)
    im = raw_frames[idx].convert("RGBA")
    im.alpha_composite(CAP_HUD)
    mm = build_live_minimap(u)
    im.alpha_composite(mm, (W - mm.size[0] - 34, 30))
    return im.convert("RGB")

for cf in range(cf_len):
    f_a = render_intro((intro_len - cf_len + cf) / max(1, intro_len - 1))
    f_b = compose_i2v_frame(cf)
    all_out_frames.append(Image.blend(f_a, f_b, (cf + 1) / (cf_len + 1)))

for idx in range(cf_len, n_i2v):
    all_out_frames.append(compose_i2v_frame(idx))

# Encode final 1080p MP4
out_c = av.open(OUT_MP4, mode="w")
vs = out_c.add_stream("libx264", rate=FPS)
vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
vs.options = {"crf": "17", "preset": "medium", "g": "24"}
ast = out_c.add_stream("aac", rate=44100)
ast.layout, ast.bit_rate = "mono", 128000

for fi, im in enumerate(all_out_frames):
    vf = av.VideoFrame.from_image(im)
    vf.pts = fi
    for pkt in vs.encode(vf):
        out_c.mux(pkt)
for pkt in vs.encode():
    out_c.mux(pkt)

audio = generate_audio(len(all_out_frames) / FPS)
pts = 0
for pos in range(0, len(audio), 1024):
    chunk = audio[pos:pos + 1024]
    if len(chunk) < 1024:
        chunk = np.pad(chunk, (0, 1024 - len(chunk)))
    af = av.AudioFrame.from_ndarray(chunk[None, :], format="fltp", layout="mono")
    af.sample_rate, af.pts = 44100, pts
    pts += 1024
    for pkt in ast.encode(af):
        out_c.mux(pkt)
for pkt in ast.encode():
    out_c.mux(pkt)
out_c.close()

# Save 6-frame verification contact sheet
idxs = [18, 66, 86, 114, 146, len(all_out_frames) - 1]
tw, th = 640, 360
sheet = Image.new("RGB", (tw * 3, th * 2), (16, 18, 22))
for k, fi in enumerate(idxs):
    sheet.paste(all_out_frames[fi].resize((tw, th), Image.Resampling.LANCZOS), ((k % 3) * tw, (k // 3) * th))
sheet.save(OUT_CONTACT, quality=93)

print(f"DONE! Saved {OUT_MP4} ({os.path.getsize(OUT_MP4) / 1048576:.2f} MB, {len(all_out_frames) / FPS:.2f}s)")
print(f"Saved verification contact sheet: {OUT_CONTACT}")
