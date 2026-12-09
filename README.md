# 创业板ETF（159915）专属量化分析看板 — 公网部署版

本项目为 **零个人隐私、支持多人并发访问** 的 Streamlit 独立部署包，已开启 `public_mode`：
- 每位访客在侧边栏修改持仓/止盈/止损参数仅保存在各自浏览器会话中，互不干扰；
- 内置近 5 年公开前复权日 K 线 SQLite 兜底库 + 腾讯行情实时增量更新（2 分钟进程级共享缓存）。

## 免费永久公网部署（Streamlit Community Cloud，约 2 分钟）

### 第 1 步：创建 GitHub 仓库并推送本目录
1. 登录 [GitHub](https://github.com/new) 新建一个仓库（例如 `etf-159915-dashboard`，Public 或 Private 均可）。
2. 在本目录（`deploy_cloud`）打开终端执行：
   ```bash
   git init -b main
   git add .
   git commit -m "Deploy 159915 quantitative dashboard"
   git remote add origin https://github.com/<你的用户名>/etf-159915-dashboard.git
   git push -u origin main
   ```

### 第 2 步：在 Streamlit Community Cloud 一键部署
1. 打开 [https://share.streamlit.io](https://share.streamlit.io)，用 GitHub 账号登录。
2. 点击 **Create app** → **Deploy a public app from GitHub**（或选择你的仓库）。
3. 填写配置：
   - **Repository**：`<你的用户名>/etf-159915-dashboard`
   - **Branch**：`main`
   - **Main file path**：`app.py`
4. 点击 **Deploy!**，等待约 1 分钟自动安装依赖并启动，即可获得永久免费 HTTPS 分享链接（如 `https://xxx.streamlit.app`）。
