"""和熙 143㎡A · 全屋 8 空间「一镜到底 + 动态户型雷达」总剪辑封装脚本。

输入：
  - route_all8.json : 8 个空间的 1:1 真实米制坐标、视线朝向、房间高亮矩形
  - cache/i2v_clips/<shot_id>.mp4 : 各房间 5 秒真推门图生视频片段（如某房间尚未生成，可自动回退为平滑过渡提示）

输出：
  - /Users/Jingx/Downloads/和熙-143㎡A-全屋一镜到底-户型雷达精装版.mp4 (1920×1080, 24fps, H.264 + AAC)
"""
import json
import math
import os
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageChops

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
FLOORPLAN_PATH = "/Users/Jingx/Downloads/图片_20261214175831.jpg"
ROUTE_JSON = PIPELINE_ROOT / "cache" / "bare_shell_all8" / "route_all8.json"
I2V_DIR = PIPELINE_ROOT / "cache" / "i2v_clips"
OUT_MP4 = "/Users/Jingx/Downloads/和熙-143㎡A-全屋一镜到底-户型雷达精装版.mp4"

W, H = 1920, 1080
FPS = 24
CROSSFADE = 10  # ~0.42s smooth forward dissolve between rooms

CAPTIONS = {
    "01_kitchen":       ("01  —  KITCHEN",          "U 形厨房",      "水槽靠窗，冰箱与灶台分列两侧，奶油微水泥与大理石质感统一"),
    "02_living":        ("02  —  LIVING ROOM",      "南向宽厅",      "开间约 5.4 米，从过道横梁门洞推入，全景落地窗引入江景晨光"),
    "03_living_dining": ("03  —  LIVING & DINING",  "通透客餐厅",    "南北无隔墙贯通，餐厨一体动线舒展流畅"),
    "04_balcony":       ("04  —  UTILITY BALCONY",  "生活阳台",      "洗烘家政柜与洞石台盆嵌入尽头，兼顾收纳与景观采光"),
    "05_sw_suite":      ("05  —  BEDROOM SUITE",    "南向次卧套房",  "西南向独立套房，推门即见开阔南窗与柔和静谧卧区"),
    "06_north_bed":     ("06  —  NORTH BEDROOM",    "北向次卧",      "温和奶油原木基调，兼顾安静休憩与实用收纳"),
    "07_master_suite":  ("07  —  PRIMARY SUITE",    "南向主卧套房",  "自过道推门步入，约 3.8 米奢阔面宽配全景观景窗"),
    "08_master_bath":   ("08  —  PRIMARY BATHROOM", "主卧卫浴",      "洗漱台、坐便器与独立玻璃淋浴区干湿分离依次排开"),
}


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


MM_W, MM_H = 276, 200
fp_gray = ImageOps.grayscale(fp_crop.resize((MM_W, MM_H), Image.Resampling.LANCZOS))
fp_inv = ImageOps.invert(fp_gray)
mm_base = Image.new("RGBA", (MM_W + 24, MM_H + 34), (16, 19, 25, 192))
mm_lines = Image.new("RGBA", (MM_W, MM_H), (255, 255, 255, 0))
mm_lines.putalpha(fp_inv.point(lambda p: min(235, int(max(0, p - 22) * 1.48))))
mm_base.alpha_composite(mm_lines, (12, 10))
ImageDraw.Draw(mm_base).rectangle([0, 0, mm_base.size[0] - 1, mm_base.size[1] - 1], outline=(255, 255, 255, 55), width=1)


def build_room_minimap(route: dict, u: float):
    mm = mm_base.copy()
    ov = Image.new("RGBA", mm.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Room amber highlight
    for (x0, y0, x1, y1) in route["rects"]:
        rx0, ry0, rx1, ry1 = meter_rect_to_px(x0, y0, x1, y1, MM_W, MM_H)
        d.rectangle([rx0 + 12, ry0 + 10, rx1 + 12, ry1 + 10], fill=(238, 174, 92, 120), outline=(255, 214, 145, 225), width=2)

    s, e = route["start_cam"], route["end_cam"]
    ts, te = route["start_tgt"], route["end_tgt"]
    ps = meter_pt_to_px(s[0], s[1], MM_W, MM_H)
    pe = meter_pt_to_px(e[0], e[1], MM_W, MM_H)
    d.line([(ps[0] + 12, ps[1] + 10), (pe[0] + 12, pe[1] + 10)], fill=(255, 110, 92, 165), width=2)

    ease = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, u)))
    cx = s[0] + (e[0] - s[0]) * ease
    cy = s[1] + (e[1] - s[1]) * ease
    tx = ts[0] + (te[0] - ts[0]) * ease
    ty = ts[1] + (te[1] - ts[1]) * ease

    px, py = meter_pt_to_px(cx, cy, MM_W, MM_H)
    tpx, tpy = meter_pt_to_px(tx, ty, MM_W, MM_H)
    px += 12
    py += 10
    tpx += 12
    tpy += 10

    ang = math.atan2(tpy - py, tpx - px)
    fov = math.radians(32)
    r_cone = 46
    d.polygon([
        (px, py),
        (px + r_cone * math.cos(ang - fov), py + r_cone * math.sin(ang - fov)),
        (px + r_cone * math.cos(ang), py + r_cone * math.sin(ang)),
        (px + r_cone * math.cos(ang + fov), py + r_cone * math.sin(ang + fov)),
    ], fill=(255, 96, 76, 118))
    d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(255, 72, 56, 255), outline=(255, 255, 255, 240), width=2)

    dist = math.hypot(e[0] - s[0], e[1] - s[1]) * ease
    d.text((12, MM_H + 12), f"实时机位 ({cx:.1f}m, {cy:.1f}m) · 推进 {dist:.1f}m", font=F_SMALL, fill=(238, 232, 224, 225))
    mm.alpha_composite(ov)
    return mm


grad_arr = np.zeros((H, W, 4), dtype=np.uint8)
yy = np.linspace(0.0, 1.0, H)[:, None]
xx = np.linspace(0.0, 1.0, W)[None, :]
v_mask = np.clip((yy - 0.64) / 0.36, 0.0, 1.0) ** 1.45
h_mask = 1.0 - 0.35 * np.clip((xx - 0.35) / 0.65, 0.0, 1.0)
grad_arr[:, :, :3] = (12, 14, 18)
grad_arr[:, :, 3] = np.clip(v_mask * h_mask * 190.0, 0, 195).astype(np.uint8)
SCRIM_BASE = Image.fromarray(grad_arr, mode="RGBA")


def build_caption_layer(shot_id: str):
    eyebrow, title, desc = CAPTIONS[shot_id]
    hud = SCRIM_BASE.copy()
    d = ImageDraw.Draw(hud)
    d.text((64, H - 182), eyebrow, font=F_EYEBROW, fill=(235, 224, 210, 215))
    d.text((64, H - 148), title, font=F_CAP_TITLE, fill=(255, 255, 255, 252))
    d.text((64, H - 84), desc, font=F_CAP_DESC, fill=(242, 240, 236, 230))
    disc = "AI 精装样板间，装修及景观仅供参考"
    db = d.textbbox((0, 0), disc, font=F_SMALL)
    d.text((W - (db[2] - db[0]) - 36, H - 38), disc, font=F_SMALL, fill=(255, 255, 255, 165))
    return hud


FP_INTRO_W = 1040
FP_INTRO_H = int(fp_crop.size[1] * FP_INTRO_W / fp_crop.size[0])
fp_intro_resized = fp_crop.resize((FP_INTRO_W, FP_INTRO_H), Image.Resampling.LANCZOS)


def render_card(u: float, is_outro=False):
    bg = Image.new("RGB", (W, H), (247, 245, 241))
    px = W - FP_INTRO_W - 110
    py = (H - FP_INTRO_H) // 2
    paper = Image.new("RGB", (FP_INTRO_W, FP_INTRO_H), (247, 245, 241))
    bg.paste(ImageChops.multiply(fp_intro_resized, paper), (px, py))

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    if not is_outro:
        if u < 0.55:
            alpha = int(105 * math.sin(min(1.0, u / 0.55) * math.pi))
            rects = [(5.5, 8.9, 9.4, 11.65), (5.3, 0.0, 10.7, 8.9)]
            chapter = "01 / 餐厨 · 南向宽厅 · 生活阳台"
        else:
            alpha = int(105 * math.sin(((u - 0.55) / 0.45) * math.pi))
            rects = [(0.0, 0.0, 5.3, 4.4), (12.5, 6.4, 17.5, 9.9), (13.7, 0.0, 17.5, 6.4)]
            chapter = "02 / 过道推入主卧套房 · 次卧空间"
    else:
        alpha = int(75 * (1.0 - abs(u - 0.5) * 1.4))
        rects = [(5.3, 0.0, 10.7, 8.9), (13.7, 0.0, 17.5, 6.4)]
        chapter = "和熙 · 143 平米 A 户型全景漫游"

    for (x0, y0, x1, y1) in rects:
        rx0, ry0, rx1, ry1 = meter_rect_to_px(x0, y0, x1, y1, FP_INTRO_W, FP_INTRO_H)
        od.rectangle([px + rx0, py + ry0, px + rx1, py + ry1], fill=(228, 152, 88, max(0, alpha)))

    out = bg.convert("RGBA")
    out.alpha_composite(ov)
    d = ImageDraw.Draw(out)
    lx = 118
    d.text((lx, 132), "H E X I  /  1 4 3 A", font=F_EYEBROW, fill=(142, 128, 116, 255))
    d.line([(lx, 170), (lx + 110, 170)], fill=(116, 40, 34, 140), width=2)
    d.text((lx, 286), "和 熙", font=F_TITLE_BIG, fill=(112, 34, 28, 255))
    d.text((lx, 410), "建面约 143 平米 / A 户型", font=F_SUB_BIG, fill=(42, 38, 35, 255))
    d.text((lx, 458), "四室两厅三卫  ·  一镜推门精装漫游", font=F_SUB_MED, fill=(122, 114, 106, 255))
    d.text((lx, 620), chapter, font=F_SUB_MED, fill=(112, 34, 28, 225))
    return out.convert("RGB")


def generate_audio(duration_sec, sr=44100):
    n = int(duration_sec * sr)
    sig = np.zeros(n, dtype=np.float32)
    chords = [
        [261.63, 329.63, 392.00, 493.88, 587.33],
        [174.61, 261.63, 329.63, 440.00, 523.25],
        [220.00, 261.63, 329.63, 392.00, 493.88],
        [196.00, 246.94, 329.63, 392.00, 440.00],
    ]
    for ci in range(int(math.ceil(duration_sec / 4.0))):
        i0 = int(ci * 4.0 * sr)
        i1 = min(n, int((ci * 4.0 + 5.2) * sr))
        if i0 >= n:
            break
        lt = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False, dtype=np.float32)
        env = np.minimum(1.0, lt / 0.8) * np.exp(-lt * 0.42)
        for ni, freq in enumerate(chords[ci % len(chords)]):
            sig[i0:i1] += 0.045 * env * np.sin(2.0 * np.pi * freq * lt)
            pt = lt - ni * 0.32
            pm = pt >= 0.0
            if np.any(pm):
                pe = np.zeros_like(lt)
                pe[pm] = np.minimum(1.0, pt[pm] / 0.025) * np.exp(-pt[pm] * 1.35)
                sig[i0:i1] += 0.055 * pe * (np.sin(2.0 * np.pi * freq * lt) + 0.25 * np.sin(4.0 * np.pi * freq * lt))
    fi, fo = min(n, int(1.5 * sr)), min(n, int(2.5 * sr))
    sig[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return sig / (float(np.max(np.abs(sig))) + 1e-6) * 0.48


def main():
    routes = json.loads(ROUTE_JSON.read_text(encoding="utf-8"))
    route_map = {r["shot_id"]: r for r in routes}

    # Load all available I2V room clips in route order
    clip_frames = {}
    active_ids = []
    for r in routes:
        sid = r["shot_id"]
        mp4 = I2V_DIR / f"{sid}.mp4"
        if mp4.exists():
            c = av.open(str(mp4))
            frames = [f.to_image().convert("RGB").resize((W, H), Image.Resampling.LANCZOS) for f in c.decode(video=0)]
            c.close()
            clip_frames[sid] = frames
            active_ids.append(sid)
            print(f"Loaded clip {sid}: {len(frames)} frames ({len(frames)/FPS:.2f}s)", flush=True)
        else:
            print(f"SKIP missing clip: {mp4}", flush=True)

    assert active_ids, f"No clips found in {I2V_DIR}"
    cap_layers = {sid: build_caption_layer(sid) for sid in active_ids}

    intro_len, outro_len = 108, 60
    segments = [("INTRO", intro_len)] + [(sid, len(clip_frames[sid])) for sid in active_ids] + [("OUTRO", outro_len)]

    def get_frame(key, idx, seg_len):
        u = idx / max(1, seg_len - 1)
        if key == "INTRO":
            return render_card(u, is_outro=False)
        if key == "OUTRO":
            return render_card(u, is_outro=True)
        im = clip_frames[key][min(len(clip_frames[key]) - 1, idx)].convert("RGBA")
        im.alpha_composite(cap_layers[key])
        mm = build_room_minimap(route_map[key], u)
        im.alpha_composite(mm, (W - mm.size[0] - 34, 30))
        return im.convert("RGB")

    out_c = av.open(OUT_MP4, mode="w")
    vs = out_c.add_stream("libx264", rate=FPS)
    vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
    vs.options = {"crf": "17", "preset": "medium", "g": "24"}
    ast = out_c.add_stream("aac", rate=44100)
    ast.layout, ast.bit_rate = "mono", 128000

    f_idx = 0
    for si, (key, slen) in enumerate(segments):
        s_i = CROSSFADE if si > 0 else 0
        e_i = slen - CROSSFADE if si < len(segments) - 1 else slen
        for i in range(s_i, e_i):
            vf = av.VideoFrame.from_image(get_frame(key, i, slen))
            vf.pts = f_idx
            for pkt in vs.encode(vf):
                out_c.mux(pkt)
            f_idx += 1
        if si < len(segments) - 1:
            nk, nl = segments[si + 1]
            for cf in range(CROSSFADE):
                blended = Image.blend(
                    get_frame(key, slen - CROSSFADE + cf, slen),
                    get_frame(nk, cf, nl),
                    (cf + 1) / (CROSSFADE + 1),
                )
                vf = av.VideoFrame.from_image(blended)
                vf.pts = f_idx
                for pkt in vs.encode(vf):
                    out_c.mux(pkt)
                f_idx += 1
    for pkt in vs.encode():
        out_c.mux(pkt)

    audio = generate_audio(f_idx / FPS)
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
    print(f"DONE! Saved {OUT_MP4} ({os.path.getsize(OUT_MP4) / 1048576:.2f} MB, {f_idx / FPS:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
