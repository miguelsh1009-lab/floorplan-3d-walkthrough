"""Cinematic architectural camera choreography inspired by Edinburgh-Through-the-Lens.

Each Take defines a roll-free camera arc (bow), independent sightline arc (pan),
smooth end-velocity easing (linger), real lens focal length (mm), Cycles depth-of-field
aperture (stop), smooth rack focus (focus / rack), and per-shot exposure trim (trim).
"""
from dataclasses import dataclass
from math import pi, sin, tau


@dataclass
class Take:
    shot_id: str
    eyebrow: str
    title: str
    desc: str
    rects: list
    frames: int
    mm: float
    stop: float          # Cycles DoF f-stop (e.g. 4.0 - 8.0 for crisp architectural depth)
    trim: float          # Per-room exposure offset (EV)
    a: tuple             # ((cam_x, cam_y, cam_z), (tgt_x, tgt_y, tgt_z)) at t=0
    b: tuple             # ((cam_x, cam_y, cam_z), (tgt_x, tgt_y, tgt_z)) at t=1
    focus: tuple         # (focus_dist_start_m, focus_dist_end_m)
    bow: tuple = (0.0, 0.0, 0.0)
    pan: tuple = (0.0, 0.0, 0.0)
    linger: float = 0.22
    rack: tuple = (0.10, 0.90)

    def evaluate(self, t: float):
        """Returns (cam_pos, look_target, focal_mm, fstop, focus_dist, exposure_trim)."""
        u = t - self.linger * sin(tau * t) / tau
        curve = lambda m, q, r: tuple(x + (y - x) * u + z * sin(pi * u) for x, y, z in zip(m, q, r))
        pos = curve(self.a[0], self.b[0], self.bow)
        tgt = curve(self.a[1], self.b[1], self.pan)
        v = max(0.0, min(1.0, (t - self.rack[0]) / max(1e-5, self.rack[1] - self.rack[0])))
        v = v * v * (3.0 - 2.0 * v)
        f_dist = 1.0 / ((1.0 - v) / self.focus[0] + v / self.focus[-1])
        return pos, tgt, self.mm, self.stop, f_dist, self.trim


# 和熙 143㎡A (17.50m x 11.65m) 8-Room Architectural Walkthrough Itinerary
HEXI_TAKES = [
    Take(
        shot_id="01_kitchen",
        eyebrow="01  —  KITCHEN",
        title="U 形厨房",
        desc="水槽靠窗，冰箱与灶台分列两侧，动线高效流畅",
        rects=[(5.5, 8.9, 9.4, 11.65)],
        frames=24, mm=23.0, stop=5.6, trim=-0.05,
        a=((6.45, 9.30, 1.46), (8.25, 11.10, 1.12)),
        b=((7.15, 9.68, 1.46), (7.55, 11.30, 1.16)),
        focus=(2.3, 1.9),
        bow=(0.06, -0.04, 0.01),
        pan=(0.05, 0.0, 0.02),
    ),
    Take(
        shot_id="02_living",
        eyebrow="02  —  LIVING ROOM",
        title="南向宽厅",
        desc="开间约 5.4 米，全景落地窗引入充沛采光，沿窗可步入生活阳台",
        rects=[(5.3, 0.0, 10.7, 4.8)],
        frames=24, mm=23.0, stop=5.0, trim=-0.08,
        a=((9.85, 4.45, 1.36), (6.50, 1.55, 0.96)),
        b=((9.10, 3.55, 1.34), (6.28, 1.85, 0.94)),
        focus=(4.2, 3.3),
        bow=(0.14, -0.06, -0.02),
        pan=(0.0, 0.08, 0.02),
    ),
    Take(
        shot_id="03_living_dining",
        eyebrow="03  —  LIVING & DINING",
        title="通透客餐厅",
        desc="从窗边回望，客厅与餐厅之间无隔墙，尺度舒展通透",
        rects=[(5.3, 0.0, 10.7, 8.9)],
        frames=24, mm=22.0, stop=6.3, trim=0.05,
        a=((8.95, 1.90, 1.44), (7.60, 6.20, 1.08)),
        b=((8.45, 2.55, 1.44), (7.70, 6.80, 1.08)),
        focus=(4.6, 4.3),
        bow=(0.10, 0.04, 0.0),
        pan=(0.04, 0.0, 0.02),
    ),
    Take(
        shot_id="04_balcony",
        eyebrow="04  —  UTILITY BALCONY",
        title="生活阳台",
        desc="洗手池与吊柜布置在阳台尽头，兼顾收纳与采光通风",
        rects=[(10.7, 0.0, 13.7, 1.4)],
        frames=24, mm=24.0, stop=5.6, trim=-0.15,
        a=((11.15, 0.86, 1.40), (13.30, 0.70, 1.12)),
        b=((11.75, 0.80, 1.40), (13.30, 0.70, 1.14)),
        focus=(2.2, 1.6),
        bow=(0.0, 0.04, 0.0),
    ),
    Take(
        shot_id="05_sw_suite",
        eyebrow="05  —  BEDROOM SUITE",
        title="南向次卧套房",
        desc="西南向套房布局，独立卫浴与书桌分区明晰",
        rects=[(0.0, 0.0, 5.3, 4.4)],
        frames=24, mm=22.5, stop=4.5, trim=0.0,
        a=((2.40, 0.85, 1.38), (4.20, 2.65, 1.00)),
        b=((2.95, 1.18, 1.38), (4.00, 2.75, 1.00)),
        focus=(2.6, 2.1),
        bow=(-0.06, 0.05, 0.0),
    ),
    Take(
        shot_id="06_north_bed",
        eyebrow="06  —  NORTH BEDROOM",
        title="北向次卧",
        desc="浅橄榄绿墙面与柔和床品相呼应，静谧舒适",
        rects=[(12.5, 6.4, 15.6, 9.9)],
        frames=24, mm=23.0, stop=4.5, trim=0.04,
        a=((12.95, 9.15, 1.38), (14.65, 7.80, 1.00)),
        b=((13.32, 8.62, 1.38), (14.70, 7.90, 1.00)),
        focus=(2.3, 1.8),
        bow=(0.04, -0.04, 0.0),
    ),
    Take(
        shot_id="07_master_suite",
        eyebrow="07  —  PRIMARY SUITE",
        title="南向主卧套房",
        desc="约 3.8 米奢阔面宽，配备整墙步入式衣帽区与观景飘窗",
        rects=[(13.7, 0.0, 17.5, 6.4)],
        frames=24, mm=22.5, stop=4.5, trim=-0.02,
        a=((16.55, 5.10, 1.40), (14.80, 2.15, 1.00)),
        b=((16.18, 4.25, 1.40), (14.85, 2.38, 1.00)),
        focus=(3.3, 2.5),
        bow=(0.08, -0.05, 0.0),
    ),
    Take(
        shot_id="08_master_bath",
        eyebrow="08  —  PRIMARY BATHROOM",
        title="主卧卫浴",
        desc="洗漱台、坐便器与独立玻璃淋浴区依次排开",
        rects=[(15.6, 6.4, 17.5, 9.9)],
        frames=24, mm=22.0, stop=5.0, trim=0.02,
        a=((16.05, 6.85, 1.40), (17.15, 8.20, 1.10)),
        b=((16.25, 7.38, 1.40), (17.15, 8.45, 1.10)),
        focus=(1.8, 1.5),
        bow=(-0.03, 0.02, 0.0),
    ),
]
