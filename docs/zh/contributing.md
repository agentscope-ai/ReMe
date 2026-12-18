# 开源贡献

从可以复现的输入开始。改 CLI 或 Job 时，一起更新配置、Skill 和示例。改插件时，在插件目录用模拟数据覆盖一次成功和一次重试。请移除日志中的令牌、用户路径和真实对话。

在仓库根目录用 Python 3.11 以上版本和 Rust 工具链运行以下检查。

```bash
python -m pip install ./rust -e ".[dev,core]"
python -m pytest tests -q
pre-commit run --all-files
```

中英文指南分别写在 `docs/zh/` 和 `docs/en/`。修改后用 Node.js 22.13 或以上版本检查站点。

```bash
cd github-pages
npm ci
npm test
npm run build
```

提交 PR 时写清复现方法、验证结果以及对已有工作区的影响。[反馈问题](https://github.com/agentscope-ai/ReMe/issues)时附最小示例。
