# 前端运行说明

本目录下的 \`app/app.py\` 是新增的 Streamlit 前端入口，不会覆盖或修改后端文件。

## 安装依赖

在仓库根目录执行：

\`\`\`bash
pip install -r requirements-frontend.txt --extra-index-url https://download.pytorch.org/whl/cu128
\`\`\`

如果使用 CPU 版 PyTorch，可去掉 \`--extra-index-url\`。

## 启动

在仓库根目录执行：

\`\`\`bash
streamlit run app/app.py
\`\`\`

前端通过 \`from backend.predict import predict\` 调用现有后端，传入 PIL RGB 图片对象。页面展示图片预览、识别类别、垃圾类别、置信度、Top-3 候选和投放建议。

## 说明

- 未修改 \`backend/\`、\`train/\`、\`models/\`、原 \`requirements.txt\` 或 README。
- 首次识别会触发后端模型加载，可能比后续识别耗时更长。
- 若识别失败，页面会显示错误详情，便于定位模型权重或 Python 环境问题。
