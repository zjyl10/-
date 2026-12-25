"""Streamlit 前端：智能垃圾分类助手。"""
from __future__ import annotations

import io
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from backend.predict import predict  # noqa: E402


st.set_page_config(
    page_title="智能垃圾分类助手",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f8f4; }
    [data-testid="stHeader"] { background: rgba(245,248,244,.85); }
    .hero {
        padding: 1.6rem 1.8rem; border-radius: 18px;
        background: linear-gradient(115deg,#14532d,#24845a);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; margin: 0 0 .35rem 0; font-size: 2rem; }
    .hero p { color: #e4f4e9; margin: 0; font-size: 1rem; }
    .result-card {
        background: white; border: 1px solid #e4ebe4;
        border-radius: 16px; padding: 1.1rem 1.2rem;
        min-height: 116px;
    }
    .result-label { color:#64756a; font-size:.88rem; margin-bottom:.35rem; }
    .result-value { color:#174b32; font-size:1.55rem; font-weight:700; }
    .tip-card {
        background:#edf7ef; border-left:5px solid #26945d;
        border-radius:10px; padding:1rem 1.1rem; color:#214d35;
    }
    .small-muted { color:#718078; font-size:.88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>♻️ 智能垃圾分类助手</h1>
      <p>上传生活物品照片，AI 自动识别物品类别，并提供垃圾分类与投放建议。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("使用说明")
    st.markdown("1. 上传一张清晰的物品照片。")
    st.markdown("2. 点击「开始识别」。")
    st.markdown("3. 查看识别结果、候选类别和投放建议。")
    st.divider()
    st.caption("模型推理由项目后端 backend/predict.py 提供。")
    st.caption("支持 JPG、JPEG、PNG、WEBP 图片。")

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("📷 上传图片")
    uploaded = st.file_uploader(
        "选择需要识别的垃圾图片",
        type=["jpg", "jpeg", "png", "webp"],
        help="建议主体完整、光线充足，尽量避免多个物品同时入镜。",
    )
    if uploaded is not None:
        try:
            preview = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
            st.image(preview, caption="待识别图片", use_container_width=True)
        except Exception as exc:
            preview = None
            st.error("图片无法读取，请更换文件后重试。")
            st.caption(str(exc))
    else:
        preview = None
        st.info("请先上传一张图片。")

    run = st.button(
        "🔍 开始识别",
        type="primary",
        use_container_width=True,
        disabled=preview is None,
    )

if run and preview is not None:
    with st.spinner("模型正在分析图片，请稍候……"):
        try:
            st.session_state["prediction_result"] = predict(preview)
            st.session_state["prediction_error"] = None
        except Exception as exc:
            st.session_state["prediction_result"] = None
            st.session_state["prediction_error"] = str(exc)

with right:
    st.subheader("🧠 识别结果")
    error = st.session_state.get("prediction_error")
    result = st.session_state.get("prediction_result")

    if error:
        st.error("识别失败。请检查模型文件、依赖环境及后端配置。")
        with st.expander("查看错误详情"):
            st.code(error)
    elif result:
        name = result.get("class", "未知")
        confidence = float(result.get("confidence", 0.0))
        category = result.get("category", "未分类")
        time_ms = result.get("time_ms")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                '<div class="result-card"><div class="result-label">识别物品</div>'
                f'<div class="result-value">{name}</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                '<div class="result-card"><div class="result-label">垃圾类别</div>'
                f'<div class="result-value">{category}</div></div>',
                unsafe_allow_html=True,
            )
        st.write("")
        st.markdown("**模型置信度**")
        st.progress(max(0.0, min(confidence, 1.0)))
        st.caption(f"{confidence * 100:.2f}%")
        st.markdown("**投放建议**")
        st.markdown(
            '<div class="tip-card">' + str(result.get("tip", "暂无投放建议")) + '</div>',
            unsafe_allow_html=True,
        )
        if time_ms is not None:
            st.caption(f"本次推理耗时：{float(time_ms):.2f} ms")
    else:
        st.info("识别结果将在这里显示。")

if result := st.session_state.get("prediction_result"):
    st.divider()
    st.subheader("📊 Top-3 候选类别")
    top3 = result.get("top3", [])
    if top3:
        chart_data = {
            str(item[0]): float(item[1]) * 100
            for item in top3
            if isinstance(item, (list, tuple)) and len(item) == 2
        }
        if chart_data:
            st.bar_chart(chart_data, horizontal=True, y_label="置信度（%）")
            st.caption("候选类别按模型输出概率排序；概率越高，模型越倾向于该类别。")
    else:
        st.caption("后端未返回 Top-3 数据。")

st.divider()
st.markdown(
    '<p class="small-muted" style="text-align:center;">人工智能导论课程项目 · 智能垃圾分类助手</p>',
    unsafe_allow_html=True,
)
