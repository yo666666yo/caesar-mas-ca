# 2026-12-25 那次 baseline 作业（r5）的记录

这个目录只作记录，现在的评测用不到它。r5 用 v2 规程跑了两个 baseline 的 GAIA 127 题和 BrowseComp 300 题，搜索（EnhancedSearch / `search_pro`）、网页（WebFetch）和判分（`deepseek-v4-pro`）都走阿里百炼。结果文件里写着 `"protocol": "numbered-web-v2"`。2026-12-31 定了以后的搜索用 DeepSeek，所以仓库里的 v2 接的是 DeepSeek，见仓库 README 的「v2 评测规程」。

- 除了 `gates.py` 以外，这里的程序都依赖原来那台机器（共享盘、加密信封、快照），不能直接运行。[RUN.md](RUN.md) 是原来的启动命令和参数，写的是交接包里的路径。`handoff.json` 是原作业各文件的校验值。
- `gates.py` 里的 `inspect_trace` 检查一条 v2 轨迹的格式对不对，新跑的 v2 轨迹也可以用它查。
- 交接包里的三条示例轨迹含题目和参考答案，没有放进仓库。
- 仓库历史里的提交 `565463b` 就是 r5 的代码，它的树是 `d1ed1296f3442ff5d81f030cbe59eb7f8f59b23d`，和作业记录的一致。提交 `cd3850f` 里有一个不依赖原机器、能直接走百炼的版本（`serve.py`），决定用 DeepSeek 以后拿掉了。
