# 离线阅读与维护

[课程主页](../README.md) · [追踪更新](../research/watch.md)

双击仓库根目录的 `study.html`，或在浏览器中打开。阅读、切换讲义、查找与调节演示均在本机执行，外部文献需要联网。章节标记保存在当前浏览器的本地存储。隐私模式、文件位置变化或浏览器限制可能让记录失效。建议同时把长期笔记写到 `notes/`，该目录不纳入版本管理。运行实验仍须用终端。

Markdown 是正文源文件。修改讲义后，在仓库根目录执行以下命令重新生成阅读版。构建器仅适用于本仓库自己维护且信任的 Markdown。使用原生 MathML 预排数学公式，推荐使用较新的 Chrome、Safari 或 Firefox。

```bash
python3 -m venv .reader-env
source .reader-env/bin/activate
python3 -m pip install -r tools/requirements.txt
python3 tools/build_reader.py
```

重建时会验证讲义中的本地链接，生成文件不需要运行时脚本服务。新增专题要同时更新 `tools/build_reader.py` 的目录。实验测试与构建相互独立，运行测试请回到含 PyTorch 的环境。
