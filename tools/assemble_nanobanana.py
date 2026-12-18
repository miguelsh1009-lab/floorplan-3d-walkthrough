"""Nano Banana 精装实拍稿 -> 1080p 24fps 丝滑亚像素 Ken Burns 户型漫游合成器。

支持两种模式：
  1. --preview-living : 仅用已通过验收的客厅样板稿快速合成 12s 预览片
  2. 默认全屋模式     : 读取 cache/nanobanana_rooms/<shot_id>.jpg 全部 8 个空间合成完整成片
"""
import argparse
import math
import os
import sys
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageChops

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT / "src"))
from itinerary import HEXI_TAKES

FLOORPLAN_PATH = "/Users/Jingx/Downloads/图片_20261214175831.jpg"
NB_ROOMS_DIR = PIPELINE_ROOT / "cache" / "nanobanana_rooms"
OUT_FULL = "/Users/Jingx/Downloads/和熙-143㎡A-户型漫游-NanoBanana精装版.mp4"
OUT_PREVIEW = "/Users/Jingx/Downloads/和熙-143㎡A-客厅样板-NanoBanana漫游预览.mp4"

W, H = 1920, 1080
FPS = 24
CROSSFADE = 12

# Per-room silky Ken Burns choreography: (scale_start, scale_end, pan_x_start, pan_x_end, pan_y_start, pan_y_end)
# pan_x / pan_y in normalized [-1, +1] range of available margin
KB_MOVES = {
    "01_kitchen":       (1.00, 1.09, -0.35,  0.35,  0.00, -0.10),
    "02_living":        (1.00, 1.10,  0.30, -0.25,  0.05, -0.05),
    "03_living_dining": (1.09, 1.00, -0.20,  0.25, -0.05,  0.05),
    "04_balcony":       (1.00, 1.09, -0.25,  0.25,  0.05, -0.05),
    "05_sw_suite":      (1.00, 1.08,  0.25, -0.25,  0.00,  0.00),
    "06_north_bed":     (1.08, 1.00, -0.25,  0.25,  0.00, -0.05),
    "07_master_suite":  (1.00, 1.10,  0.30, -0.30,  0.05, -0.05),
    "08_master_bath":   (1.00, 1.08, -0.25,  0.25,  0.00,  0.00),
}


def load_font(paths, size):
    for fp in paths:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


SERIF_FONTS = [
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
]
SANS_FONTS = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]

F_TITLE_BIG = load_font(SERIF_FONTS, 92)
F_SUB_BIG = load_font(SANS_FONTS, 30)
F_SUB_MED = load_font(SANS_FONTS, 24)
F_EYEBROW = load_font(SANS_FONTS, 20)
F_CAP_EYEBROW = load_font(SANS_FONTS, 19)
F_CAP_TITLE = load_font(SERIF_FONTS, 48)
F_CAP_DESC = load_font(SANS_FONTS, 23)
F_DISCLAIM = load_font(SANS_FONTS, 15)

raw_fp = Image.open(FLOORPLAN_PATH).convert("RGB")
rw, rh = raw_fp.size
fp_crop = raw_fp.crop((int(rw * 0.102), int(rh * 0.228), int(rw * 0.608), int(rh * 0.875)))


def meter_rect_to_crop_px(x0, y0, x1, y1, cw, ch):
    u0 = 0.135 + (x0 / 17.50) * (0.878 - 0.135)
    u1 = 0.135 + (x1 / 17.50) * (0.878 - 0.135)
    v0 = 0.145 + ((11.65 - y1) / 11.65) * (0.848 - 0.145)
    v1 = 0.145 + ((11.65 - y0) / 11.65) * (0.848 - 0.145)
    return (int(u0 * cw), int(v0 * ch), int(u1 * cw), int(v1 * ch))


MM_W, MM_H = 248, 180
fp_gray = ImageOps.grayscale(fp_crop.resize((MM_W, MM_H), Image.Resampling.LANCZOS))
fp_inv = ImageOps.invert(fp_gray)
mm_base = Image.new("RGBA", (MM_W + 20, MM_H + 16), (18, 22, 28, 175))
mm_lines = Image.new("RGBA", (MM_W, MM_H), (255, 255, 255, 0))
mm_lines.putalpha(fp_inv.point(lambda p: min(230, int(max(0, p - 24) * 1.45))))
mm_base.alpha_composite(mm_lines, (10, 8))


def build_minimap(rects):
    mm = mm_base.copy()
    hl = Image.new("RGBA", mm.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(hl)
    for (x0, y0, x1, y1) in rects:
        rx0, ry0, rx1, ry1 = meter_rect_to_crop_px(x0, y0, x1, y1, MM_W, MM_H)
        d.rectangle(
            [rx0 + 10, ry0 + 8, rx1 + 10, ry1 + 8],
            fill=(238, 174, 92, 165),
            outline=(255, 214, 145, 235),
            width=2,
        )
    mm.alpha_composite(hl)
    ImageDraw.Draw(mm).rectangle([0, 0, mm.size[0] - 1, mm.size[1] - 1], outline=(255, 255, 255, 45), width=1)
    return mm


grad_arr = np.zeros((H, W, 4), dtype=np.uint8)
yy = np.linspace(0.0, 1.0, H)[:, None]
xx = np.linspace(0.0, 1.0, W)[None, :]
v_mask = np.clip((yy - 0.62) / 0.38, 0.0, 1.0) ** 1.45
h_mask = 1.0 - 0.35 * np.clip((xx - 0.35) / 0.65, 0.0, 1.0)
grad_arr[:, :, :3] = (12, 14, 18)
grad_arr[:, :, 3] = np.clip(v_mask * h_mask * 195.0, 0, 200).astype(np.uint8)
SCRIM_IMG = Image.fromarray(grad_arr, mode="RGBA")


def build_take_hud(take):
    hud = SCRIM_IMG.copy()
    mm = build_minimap(take.rects)
    hud.alpha_composite(mm, (W - mm.size[0] - 36, 32))
    draw = ImageDraw.Draw(hud)
    draw.text((64, H - 188), take.eyebrow, font=F_CAP_EYEBROW, fill=(235, 224, 210, 210))
    draw.text((64, H - 154), take.title, font=F_CAP_TITLE, fill=(255, 255, 255, 250))
    draw.text((64, H - 88), take.desc, font=F_CAP_DESC, fill=(242, 240, 236, 228))
    disc = "AI 精装样板间，装修及景观仅供参考"
    db = draw.textbbox((0, 0), disc, font=F_DISCLAIM)
    draw.text((W - (db[2] - db[0]) - 36, H - 40), disc, font=F_DISCLAIM, fill=(255, 255, 255, 165))
    return hud


FP_INTRO_W = 1040
FP_INTRO_H = int(fp_crop.size[1] * FP_INTRO_W / fp_crop.size[0])
fp_intro_resized = fp_crop.resize((FP_INTRO_W, FP_INTRO_H), Image.Resampling.LANCZOS)


def render_intro_frame(u, is_outro=False, preview_only=False):
    bg = Image.new("RGB", (W, H), (247, 245, 241))
    px = W - FP_INTRO_W - 110
    py = (H - FP_INTRO_H) // 2
    paper_patch = Image.new("RGB", (FP_INTRO_W, FP_INTRO_H), (247, 245, 241))
    bg.paste(ImageChops.multiply(fp_intro_resized, paper_patch), (px, py))

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    if preview_only:
        alpha = int(105 * math.sin(min(1.0, max(0.0, u)) * math.pi))
        zone_rects = [(5.3, 0.0, 10.7, 4.8)]
        chapter = "02 / 南向宽厅 · 精装实拍样板预览" if not is_outro else "和熙 · 143 平米 A 户型精装漫游"
    elif not is_outro:
        if u < 0.55:
            alpha = int(105 * math.sin(min(1.0, u / 0.55) * math.pi))
            zone_rects = [(5.5, 8.9, 9.4, 11.65), (5.3, 0.0, 10.7, 8.9)]
            chapter = "01 / 玄关 · 餐厨 · 客厅"
        else:
            alpha = int(105 * math.sin(((u - 0.55) / 0.45) * math.pi))
            zone_rects = [(0.0, 0.0, 5.3, 4.4), (12.5, 6.4, 17.5, 9.9), (13.7, 0.0, 17.5, 6.4)]
            chapter = "02 / 主卧套房 · 次卧空间"
    else:
        alpha = int(75 * (1.0 - abs(u - 0.5) * 1.4))
        zone_rects = [(5.3, 0.0, 10.7, 8.9), (13.7, 0.0, 17.5, 6.4)]
        chapter = "和熙 · 143 平米 A 户型全景漫游"

    for (x0, y0, x1, y1) in zone_rects:
        rx0, ry0, rx1, ry1 = meter_rect_to_crop_px(x0, y0, x1, y1, FP_INTRO_W, FP_INTRO_H)
        od.rectangle([px + rx0, py + ry0, px + rx1, py + ry1], fill=(228, 152, 88, max(0, alpha)))

    bg_rgba = bg.convert("RGBA")
    bg_rgba.alpha_composite(overlay)
    draw = ImageDraw.Draw(bg_rgba)
    lx = 118
    draw.text((lx, 128), "H E X I  /  1 4 3 A", font=F_EYEBROW, fill=(142, 128, 116, 255))
    draw.line([(lx, 166), (lx + 110, 166)], fill=(116, 40, 34, 140), width=2)
    draw.text((lx, 290), "和 熙", font=F_TITLE_BIG, fill=(112, 34, 28, 255))
    draw.text((lx, 418), "建面约 143 平米 / A 户型", font=F_SUB_BIG, fill=(42, 38, 35, 255))
    draw.text((lx, 468), "四室两厅三卫  ·  精装实拍漫游", font=F_SUB_MED, fill=(122, 114, 106, 255))
    draw.text((lx, 628), chapter, font=F_SUB_MED, fill=(112, 34, 28, 220))
    draw.text((lx, H - 84), "AI 精装样板间，装修及景观仅供参考", font=F_DISCLAIM, fill=(156, 148, 140, 255))
    return bg_rgba.convert("RGB")


def ease_in_out_sine(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))


def render_ken_burns_frame(src_img: Image.Image, shot_id: str, t: float) -> Image.Image:
    """Sub-pixel smooth affine Ken Burns transform (100% jitter-free at 24fps)."""
    sw, sh = src_img.size
    # Cover-fit 16:9 crop dimensions in source space
    target_ar = W / H
    src_ar = sw / sh
    if src_ar >= target_ar:
        base_h = float(sh)
        base_w = base_h * target_ar
    else:
        base_w = float(sw)
        base_h = base_w / target_ar

    s0, s1, px0, px1, py0, py1 = KB_MOVES.get(shot_id, (1.00, 1.09, -0.2, 0.2, 0.0, 0.0))
    u = ease_in_out_sine(t)
    scale = s0 + (s1 - s0) * u
    # Extra 4% safety headroom when panning near scale=1.0
    eff_scale = max(scale, 1.04)
    crop_w = base_w / eff_scale
    crop_h = base_h / eff_scale

    avail_x = (sw - crop_w) * 0.5
    avail_y = (sh - crop_h) * 0.5
    cx = sw * 0.5 + (px0 + (px1 - px0) * u) * avail_x
    cy = sh * 0.5 + (py0 + (py1 - py0) * u) * avail_y

    x0 = cx - crop_w * 0.5
    y0 = cy - crop_h * 0.5
    sx = crop_w / W
    sy = crop_h / H

    return src_img.transform(
        (W, H),
        Image.Transform.AFFINE,
        (sx, 0.0, x0, 0.0, sy, y0),
        resample=Image.Resampling.BICUBIC,
    )


def generate_ambient_audio(duration_sec, sr=44100):
    n = int(duration_sec * sr)
    sig = np.zeros(n, dtype=np.float32)
    chords = [
        [261.63, 329.63, 392.00, 493.88, 587.33],
        [174.61, 261.63, 329.63, 440.00, 523.25],
        [220.00, 261.63, 329.63, 392.00, 493.88],
        [196.00, 246.94, 329.63, 392.00, 440.00],
    ]
    chord_dur = 4.0
    for ci in range(int(math.ceil(duration_sec / chord_dur))):
        i0 = int(ci * chord_dur * sr)
        i1 = min(n, int((ci * chord_dur + chord_dur + 1.2) * sr))
        if i0 >= n:
            break
        lt = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False, dtype=np.float32)
        pad_env = np.minimum(1.0, lt / 0.8) * np.exp(-lt * 0.42)
        for ni, freq in enumerate(chords[ci % len(chords)]):
            sig[i0:i1] += 0.045 * pad_env * np.sin(2.0 * np.pi * freq * lt)
            pt = lt - ni * 0.32
            pm = pt >= 0.0
            if np.any(pm):
                p_env = np.zeros_like(lt)
                p_env[pm] = np.minimum(1.0, pt[pm] / 0.025) * np.exp(-pt[pm] * 1.35)
                sig[i0:i1] += 0.055 * p_env * (np.sin(2.0 * np.pi * freq * lt) + 0.25 * np.sin(4.0 * np.pi * freq * lt))
    fi, fo = min(n, int(1.2 * sr)), min(n, int(2.0 * sr))
    sig[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return sig / (float(np.max(np.abs(sig))) + 1e-6) * 0.48


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-living", action="store_true", help="Render 12s living-room-only Nano Banana preview")
    args = parser.parse_args()

    if args.preview_living:
        takes = [t for t in HEXI_TAKES if t.shot_id == "02_living"]
        out_video = OUT_PREVIEW
        intro_len, room_len, outro_len = 96, 132, 60
    else:
        takes = list(HEXI_TAKES)
        out_video = OUT_FULL
        intro_len, room_len, outro_len = 132, 96, 60

    room_imgs = {}
    for t in takes:
        p = NB_ROOMS_DIR / f"{t.shot_id}.jpg"
        assert p.exists(), f"Missing Nano Banana room render: {p}"
        im = Image.open(p).convert("RGB")
        arr = np.asarray(im.resize((320, 180)), dtype=np.float32)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        assert lum.mean() > 30.0 and lum.std() > 15.0, f"QA fail on {p}: lum={lum.mean():.1f}"
        room_imgs[t.shot_id] = im
        print(f"  QA PASS {t.shot_id}: {im.size[0]}x{im.size[1]}, lum={lum.mean():.1f}, std={lum.std():.1f}", flush=True)

    huds = {t.shot_id: build_take_hud(t) for t in takes}
    segments = [("INTRO", intro_len)] + [(t.shot_id, room_len) for t in takes] + [("OUTRO", outro_len)]

    def get_seg_frame(seg_key, idx, seg_len):
        u = idx / max(1, seg_len - 1)
        if seg_key == "INTRO":
            return render_intro_frame(u, is_outro=False, preview_only=args.preview_living)
        if seg_key == "OUTRO":
            return render_intro_frame(u, is_outro=True, preview_only=args.preview_living)
        rgb = render_ken_burns_frame(room_imgs[seg_key], seg_key, u)
        im = rgb.convert("RGBA")
        im.alpha_composite(huds[seg_key])
        return im.convert("RGB")

    container = av.open(out_video, mode="w")
    vstream = container.add_stream("libx264", rate=FPS)
    vstream.width, vstream.height, vstream.pix_fmt = W, H, "yuv420p"
    vstream.options = {"crf": "17", "preset": "medium", "g": "24"}
    astream = container.add_stream("aac", rate=44100)
    astream.layout, astream.bit_rate = "mono", 128000

    frame_idx = 0
    for si, (seg_key, seg_len) in enumerate(segments):
        s_i = CROSSFADE if si > 0 else 0
        e_i = seg_len - CROSSFADE if si < len(segments) - 1 else seg_len
        for i in range(s_i, e_i):
            vf = av.VideoFrame.from_image(get_seg_frame(seg_key, i, seg_len))
            vf.pts = frame_idx
            for pkt in vstream.encode(vf):
                container.mux(pkt)
            frame_idx += 1
        if si < len(segments) - 1:
            nk, nl = segments[si + 1]
            for cf in range(CROSSFADE):
                blended = Image.blend(
                    get_seg_frame(seg_key, seg_len - CROSSFADE + cf, seg_len),
                    get_seg_frame(nk, cf, nl),
                    (cf + 1) / (CROSSFADE + 1),
                )
                vf = av.VideoFrame.from_image(blended)
                vf.pts = frame_idx
                for pkt in vstream.encode(vf):
                    container.mux(pkt)
                frame_idx += 1
    for pkt in vstream.encode():
        container.mux(pkt)

    audio = generate_ambient_audio(frame_idx / FPS)
    pts = 0
    for pos in range(0, len(audio), 1024):
        chunk = audio[pos:pos + 1024]
        if len(chunk) < 1024:
            chunk = np.pad(chunk, (0, 1024 - len(chunk)))
        af = av.AudioFrame.from_ndarray(chunk[None, :], format="fltp", layout="mono")
        af.sample_rate, af.pts = 44100, pts
        pts += 1024
        for pkt in astream.encode(af):
            container.mux(pkt)
    for pkt in astream.encode():
        container.mux(pkt)
    container.close()
    print(f"DONE! Saved {out_video} ({os.path.getsize(out_video) / 1048576:.2f} MB, {frame_idx / FPS:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
