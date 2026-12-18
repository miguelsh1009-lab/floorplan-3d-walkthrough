# 项目开发约束（AGENTS.md）

1. **禁止提交大文件与敏感信息**：`cache/`、`*.mp4`、HDRI/2K 贴图包、API Key、Cookie、账号邮箱与个人凭证严禁提交至 Git。
2. **坐标与几何单一真相源**：全屋 8 空间米制坐标与高亮矩形以 `config/route_all8.json` 及 `tools/render_bare_shell_all8.py` 为准；右上角户型小地图与雷达红点必须由代码按米制坐标确定性叠加，禁止交给 AI 生成。
3. **成片验收标准**：每次调整剪辑/运镜脚本后，须抽帧目视检查无黑帧、无乱码、无穿墙遮挡与坐标偏移。
4. **Colab 算力防空转**：通过 `tools/colab/colab_flf2v_runner.sh` 运行云端任务时必须保留 `trap cleanup EXIT` 自动停机逻辑，防止空转扣费。
