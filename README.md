# 房产户型一镜到底漫游生成管线（floorplan-3d-walkthrough）

基于 **Blender 1:1 纯毛坯建模 + AI 精装首尾帧（独立视觉质检打回闭环）+ 图生视频（即梦 Seedance / Colab Wan2.1 FLF2V）+ 动态户型雷达合成** 的房产样板间漫游视频生产管线。

## 效果演示（和熙 143㎡A 公区四空间真推门一镜到底）

- **演示视频（720p / 24fps，点击可直接在线播放或下载）**：[demo/hexi_143a_public4_demo.mp4](demo/hexi_143a_public4_demo.mp4)

### 1. 成片 12 帧抽检预览（含右上角实时户型雷达高亮与移动机位红点）
![成片12帧抽检预览](demo/video_contact_sheet.jpg)

### 2. 纯毛坯 1:1 门口/室内双机位 → AI 精装重绘 + 独立质检打回（79分 → 92分 PASS）
![纯毛坯到精装首尾帧闭环对比](demo/showcase_bare_to_real.jpg)

### 3. 全屋 8 空间 1:1 推进动线与户型坐标标定总览
![全屋8空间推进动线总览](demo/route_map.jpg)

## 核心技术路线（路线 A：空间精确 + 实拍质感）

1. **1:1 建筑毛坯底图（本机 Blender Metal GPU）**：只建墙体、梁柱、门洞、落地窗与精确米制机位（去掉粗模家具），导出各空间「门口起始帧 + 室内终点帧」及结构化坐标表 `config/route_all8.json`。
2. **精装重绘与多 Agent 质检闭环**：锁定客厅精装样板为全局风格锚点，其余空间按统一材质/色温重绘，并由独立视觉质检官按 5 维量表打分（`<85` 分或存在跨视角视差/家具穿帮自动打回重绘）。
3. **真实推门一镜到底（I2V）**：使用首尾帧图生视频（即梦 Seedance 或免费云端 Colab GPU 跑 `Wan2.1-FLF2V-14B`）生成 5 秒真实 3D 视差推进片段。
4. **全屋总剪辑与动态户型雷达（Python + PyAV）**：自动将所有房间视频拼接为 `1920×1080 / 24fps` 成片，叠加片头/片尾户型高亮、右上角随房间实时切换的琥珀高亮与移动相机红点/视线扇形雷达、左下角建筑级字幕及环境钢琴配乐。

## 目录结构

```text
floorplan_3d_pipeline/
├── config/
│   └── route_all8.json               # 全屋 8 空间 1:1 真实米制坐标、视线与高亮矩形配置
├── src/
│   ├── itinerary.py                  # Take 电影级运镜参数与户型区域定义
│   └── scene_hexi.py                 # 1:1 和熙 143㎡A Cycles 完整 3D 场景脚本
├── tools/
│   ├── render_bare_shell_living.py   # 单空间（客厅）纯毛坯门口/室内双机位渲染
│   ├── render_bare_shell_all8.py     # 全屋 8 空间 16 帧纯毛坯推门双机位渲染
│   ├── wrap_i2v_radar.py             # 单段推门视频叠加实时户型雷达验证脚本
│   ├── assemble_all8_radar.py        # 全屋 8 空间一镜到底 + 动态户型雷达总剪辑脚本
│   ├── assemble_nanobanana.py        # 静态精装稿亚像素 Ken Burns 漫游合成器
│   ├── assemble.py                   # Cycles 渲染序列封装与自动质量门禁
│   └── colab/
│       ├── run_wan_flf2v.py          # Colab GPU 开源 Wan2.1-FLF2V-14B 首尾帧推理脚本
│       └── colab_flf2v_runner.sh     # Colab 自动选卡（A100/L4/H100）+ 退出自动关机防空转脚本
├── AGENTS.md
└── README.md
```

## 快速开始

```bash
# 1. 本机渲染全屋 8 空间纯毛坯推门首尾帧（16 帧）
/opt/homebrew/bin/blender --background --python tools/render_bare_shell_all8.py

# 2. （可选）使用免费 Colab GPU 跑 Wan2.1-FLF2V 首尾帧生成（退出自动 stop 防空转）
bash tools/colab/colab_flf2v_runner.sh <start.jpg> <end.jpg> <out.mp4>

# 3. 将各房间 I2V 片段放入 cache/i2v_clips/<shot_id>.mp4 后，一键剪辑全屋 1080p 动态雷达版成片
python3 tools/assemble_all8_radar.py
```

## 说明

- `cache/` 目录下的渲染帧、中间图与大体积 `.mp4` 成片均已通过 `.gitignore` 排除，不纳入 Git 版本库。
- 本仓库不包含任何 API Key、Cookie 或账号凭证。
