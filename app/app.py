"""高级产品风格 Streamlit 前端：智能垃圾分类助手。"""
from __future__ import annotations

import html
import io
import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.predict import predict, warmup  # noqa: E402

CLASS_MAP_PATH = ROOT / "backend" / "class_map.json"
with CLASS_MAP_PATH.open("r", encoding="utf-8") as f:
    CLASS_MAP = json.load(f)


@st.cache_resource(show_spinner=False)
def _warmup_model():
    """复用后端模型预热接口，避免重复初始化模型。"""
    warmup()
    return True

st.set_page_config(
    page_title="智能垃圾分类助手",
    page_icon="♻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Noto+Sans+SC:wght@400;500;600;700;800&display=swap');
    :root {
      --ink: #20231f; --muted: #777d73; --paper: #f6f6f1;
      --line: #e6e7df; --lime: #d7f36a; --panel: #ffffff;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(246,246,241,.92); }
    [data-testid="stMainBlockContainer"] { max-width: 1220px; padding-top: 2rem; padding-bottom: 3rem; }
    h1,h2,h3,p,div,span { font-family: 'DM Sans','Noto Sans SC',sans-serif; }
    .brandline { display:flex; align-items:center; justify-content:space-between; margin-bottom:1.25rem; }
    .brandmark { font-size:.82rem; font-weight:700; letter-spacing:.13em; color:#52584e; text-transform:uppercase; }
    .brandpill { display:inline-block; border:1px solid #dfe2d5; border-radius:999px; padding:.38rem .75rem; font-size:.75rem; color:#50574b; background:#fff; }
    .hero {
      background:#20251f; color:#fff; border-radius:22px; padding:2.1rem 2.25rem;
      position:relative; overflow:hidden; margin-bottom:1.65rem;
      box-shadow:0 14px 35px rgba(32,37,31,.08);
    }
    .hero:after { content:""; position:absolute; width:250px; height:250px; border-radius:50%;
      right:-65px; top:-115px; background:var(--lime); opacity:.95; }
    .hero-kicker { color:#d7f36a; font-size:.75rem; letter-spacing:.16em; font-weight:700; margin-bottom:.75rem; }
    .hero-title { color:#fff; font-size:2.35rem; line-height:1.22; font-weight:800; margin:0 0 .65rem 0; }
    .hero-copy { color:#c6cbc1; font-size:.98rem; margin:0; max-width:650px; line-height:1.8; }
    .section-kicker { color:#8a9085; font-size:.72rem; letter-spacing:.14em; font-weight:700; margin-bottom:.35rem; }
    .section-title { color:#252922; font-size:1.25rem; font-weight:750; margin:0 0 .85rem 0; }
    .category-card { background:#fff; border:1px solid var(--line); border-radius:15px; padding:1rem 1rem .95rem; min-height:142px; }
    .category-top { display:flex; align-items:center; justify-content:space-between; margin-bottom:.65rem; }
    .category-name { font-size:1rem; font-weight:750; color:#272b24; }
    .category-count { font-size:.7rem; color:#70776b; background:#f2f3ed; padding:.25rem .5rem; border-radius:999px; }
    .category-labels { color:#73796f; font-size:.82rem; line-height:1.85; }
    .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.45rem; vertical-align:middle; }
    .upload-panel { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1.2rem 1.25rem; min-height:330px; }
    .result-panel { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1.2rem 1.25rem; min-height:330px; }
    .panel-heading { font-size:1rem; font-weight:750; color:#282d25; margin-bottom:.2rem; }
    .panel-sub { color:#8a9085; font-size:.8rem; margin-bottom:1rem; }
    .result-eyebrow { color:#7d8578; font-size:.75rem; letter-spacing:.1em; font-weight:700; }
    .result-name { font-size:2rem; font-weight:800; color:#20251f; margin:.25rem 0 .15rem; }
    .result-category { display:inline-block; background:#eff5dc; color:#45552b; border-radius:999px; padding:.35rem .7rem; font-size:.82rem; font-weight:700; }
    .tip-panel { background:#222820; border-radius:17px; padding:1.25rem 1.4rem; color:#fff; margin-top:.65rem; }
    .tip-title { color:#d7f36a; font-size:.75rem; font-weight:700; letter-spacing:.12em; margin-bottom:.5rem; }
    .tip-copy { color:#f2f4ed; font-size:.95rem; line-height:1.8; }
    .footnote { color:#969b91; font-size:.76rem; text-align:center; margin-top:2rem; }
    div.stButton > button[kind="primary"] { background:#20251f; color:#fff; border:0; border-radius:10px; min-height:2.8rem; font-weight:700; }
    div.stButton > button[kind="primary"]:hover { background:#3b4436; color:#fff; border:0; }
    [data-testid="stFileUploader"] { border:1px dashed #cfd3c7; border-radius:12px; padding:.6rem; background:#fbfcf8; }
    [data-testid="stMetric"] { background:#f7f8f3; border:1px solid #eceee6; padding:.7rem .85rem; border-radius:12px; }
    [data-testid="stMetricLabel"] { color:#7b8277; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brandline">
      <div class="brandmark">OBJECT · SORTING INTELLIGENCE</div>
      <div class="brandpill">IMAGE RECOGNITION&nbsp;&nbsp; / &nbsp;&nbsp;分类助手</div>
    </div>
    <div class="hero">
      <div class="hero-kicker">SMART WASTE CLASSIFICATION</div>
      <div class="hero-title">让物品识别与垃圾分类<br>变得简单、清晰。</div>
      <p class="hero-copy">上传一张生活物品照片，查看模型识别结果、预测置信度与对应的分类投放提示。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Four disposal categories are displayed separately from the model's ten visual labels.
category_order = ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"]
category_colors = {
    "可回收物": "#5B8DEF",
    "有害垃圾": "#E16B62",
    "厨余垃圾": "#5A9B72",
    "其他垃圾": "#92978C",
}
grouped: dict[str, list[str]] = {name: [] for name in category_order}
for item in CLASS_MAP.values():
    category = item.get("category", "其他垃圾")
    grouped.setdefault(category, []).append(item.get("name", "未命名"))

st.markdown('<div class="section-kicker">01 / CLASSIFICATION GUIDE</div><div class="section-title">识别范围与分类体系</div>', unsafe_allow_html=True)
st.caption(f"当前模型类别映射包含 {len(CLASS_MAP)} 个物品识别标签，归入以下 4 大垃圾类别；实际预测类别以模型权重中的类别列表为准。")
cols = st.columns(4, gap="medium")
for col, category in zip(cols, category_order):
    labels = grouped.get(category, [])
    color = category_colors[category]
    with col:
        st.markdown(
            f'<div class="category-card"><div class="category-top"><div class="category-name"><span class="dot" style="background:{color}"></span>{html.escape(category)}</div><div class="category-count">{len(labels)} 个标签</div></div><div class="category-labels">{html.escape(" · ".join(labels))}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
st.markdown('<div class="section-kicker">02 / TRY IT</div><div class="section-title">上传图片，开始识别</div>', unsafe_allow_html=True)
left, right = st.columns([1.02, 0.98], gap="large")

with left:
    st.markdown('<div class="upload-panel"><div class="panel-heading">图片输入</div><div class="panel-sub">选择一张清晰、主体完整的物品照片</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "上传待识别图片",
        type=["jpg", "jpeg", "png", "webp"],
        help="建议一次上传一个主要物品，避免多个物品同时入镜。",
        label_visibility="collapsed",
    )
    preview = None
    if uploaded is not None:
        try:
            preview = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
            st.image(preview, caption="图片预览", use_container_width=True)
        except Exception:
            st.error("图片无法读取，请更换文件后重试。")
    else:
        st.info("支持 JPG、JPEG、PNG、WEBP 格式。")
    run = st.button("运行图像识别  →", type="primary", use_container_width=True, disabled=preview is None)
    st.markdown("</div>", unsafe_allow_html=True)

if run and preview is not None:
    with st.spinner("正在分析图片…"):
        try:
            _warmup_model()
            st.session_state["prediction_result"] = predict(preview)
            st.session_state["prediction_error"] = None
        except Exception as exc:
            st.session_state["prediction_result"] = None
            st.session_state["prediction_error"] = str(exc)

with right:
    st.markdown('<div class="result-panel"><div class="panel-heading">模型分析结果</div><div class="panel-sub">识别完成后，结果将在此处呈现</div>', unsafe_allow_html=True)
    error = st.session_state.get("prediction_error")
    result = st.session_state.get("prediction_result")
    if error:
        st.error("识别失败，请检查模型权重、依赖环境及后端配置。")
        with st.expander("查看错误详情"):
            st.code(error)
    elif result:
        name = str(result.get("class", "未知"))
        confidence = max(0.0, min(float(result.get("confidence", 0.0)), 1.0))
        category = str(result.get("category", "未分类"))
        st.markdown(f'<div class="result-eyebrow">PREDICTED OBJECT</div><div class="result-name">{html.escape(name)}</div><div class="result-category">{html.escape(category)}</div>', unsafe_allow_html=True)
        st.write("")
        metric_cols = st.columns(2)
        metric_cols[0].metric("预测置信度", f"{confidence * 100:.1f}%")
        time_ms = result.get("time_ms")
        metric_cols[1].metric("推理耗时", f"{float(time_ms):.1f} ms" if time_ms is not None else "—")
        st.markdown("**置信度分布**")
        st.progress(confidence)
    else:
        st.info("等待上传图片并运行识别。")
    st.markdown("</div>", unsafe_allow_html=True)

if result := st.session_state.get("prediction_result"):
    st.write("")
    st.markdown('<div class="section-kicker">03 / MODEL INSIGHT</div><div class="section-title">候选类别分析</div>', unsafe_allow_html=True)
    top3 = result.get("top3", [])
    if top3:
        rows = []
        for item in top3:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                rows.append((str(item[0]), float(item[1]) * 100))
        if rows:
            chart_cols = st.columns([1.2, 2])
            with chart_cols[0]:
                for rank, (label, score) in enumerate(rows, start=1):
                    st.metric(f"TOP {rank} · {label}", f"{score:.1f}%")
            with chart_cols[1]:
                st.bar_chart({label: score for label, score in rows}, horizontal=True)
    else:
        st.caption("当前后端未返回候选类别数据。")

    st.markdown(
        f'<div class="tip-panel"><div class="tip-title">DISPOSAL RECOMMENDATION · 投放建议</div><div class="tip-copy">{html.escape(str(result.get("tip", "暂无投放建议")))}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footnote">识别范围以当前模型训练标签为准 · 结果仅供分类参考</div>',
    unsafe_allow_html=True,
)
