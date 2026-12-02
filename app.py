
import sys
from pathlib import Path
import hashlib
from html import escape

import streamlit as st
import pandas as pd
from PIL import Image


# ==========================================
# 1. 프로젝트 및 AI 모듈 불러오기
# ==========================================

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from predict_harmony import (
    predict_outfit,
    predict_pair,
    hex_to_rgb,
    model_data
)

from image_processor import (
    extract_image_color,
    extract_color_palette,
    rgb_to_hex
)

from io import BytesIO
import base64
import numpy as np
from skimage.color import rgb2lab, lab2rgb
from PIL import ImageOps, ImageDraw, ImageFont
import tempfile
import streamlit.components.v1 as components
from streamlit_cropper import st_cropper

from itertools import product, combinations
from math import prod
from functools import lru_cache
from accent_harmony import analyze_accent_harmony
from color_roles import estimate_area_ratios




# ==========================================
# 2. 웹페이지 기본 설정
# ==========================================

st.set_page_config(
    page_title="CHROMA. | AI Personal Stylist",
    page_icon="◉",
    layout="wide"
)

CATEGORIES = [
    "상의",
    "하의",
    "아우터",
    "신발",
    "가방"
]

ENGLISH = {
    "상의": "TOP",
    "하의": "BOTTOM",
    "아우터": "OUTERWEAR",
    "신발": "SHOES",
    "가방": "BAG"
}


# ==========================================
# 3. CSS 디자인
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F7F6F2;
    color: #222222;
}

[data-testid="stSidebar"] {
    background-color: #EAE8E1;
}

[data-testid="stSidebar"] * {
    color: #222222;
}

.block-container {
    max-width: 1250px;
    padding-top: 3rem;
    padding-bottom: 5rem;
}

h1, h2, h3, p, label {
    color: #222222;
}

.stButton > button {
    background-color: #222222;
    color: #FFFFFF;
    border: none;
    border-radius: 2px;
    min-height: 45px;
    width: 100%;
}

.stButton > button:hover {
    background-color: #555555;
    color: #FFFFFF;
}

.brand {
    font-size: 76px;
    font-weight: 800;
    letter-spacing: -5px;
    line-height: 1;
    color: #222222;
}

.brand-caption {
    font-size: 12px;
    letter-spacing: 3px;
    color: #777777;
    margin-top: 15px;
    margin-bottom: 35px;
}

.section-label {
    font-size: 11px;
    letter-spacing: 3px;
    color: #777777;
    margin-bottom: 10px;
}

.score-number {
    font-size: 72px;
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -4px;
    color: #222222;
}

.score-caption {
    font-size: 12px;
    letter-spacing: 2px;
    color: #777777;
}
.stButton > button p,
.stButton > button span,
.stButton > button div {
    color: #FFFFFF !important;
}

.stButton > button {
    width: 100% !important;
    min-height: 50px;
}

:root { --ink:#222222; --paper:#F7F6F2; --line:#D9D6CE; }
.block-container { max-width:1120px; padding-top:2rem; padding-bottom:3rem; }
.brand { font-family: Georgia, serif; font-size:clamp(48px,8vw,82px); font-weight:400; letter-spacing:-.065em; }
.brand-caption { margin-top:8px; margin-bottom:16px; font-size:10px; }
[data-testid="stSidebar"] { border-right:1px solid var(--line); }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line); }
[data-testid="stMetricValue"] { font-variant-numeric:tabular-nums; }
[data-testid="stFileUploaderDropzone"] { padding:.65rem; border-radius:2px; }
[data-testid="stExpander"] details { border-color:var(--line); border-radius:2px; }
.stButton > button { min-height:42px; letter-spacing:.045em; }
.score-number { font-size:clamp(42px,6vw,66px); font-weight:600; }
.look-heading { display:flex; justify-content:space-between; align-items:baseline; border-top:1px solid var(--line); padding:16px 0 10px; }
.look-heading strong { font-family:Georgia,serif; font-size:28px; font-weight:400; }
.look-heading span { font-size:24px; font-variant-numeric:tabular-nums; }
.role-line { display:grid; grid-template-columns:26px minmax(65px,1fr) minmax(70px,1fr) auto; gap:10px; align-items:center; padding:9px 0; border-bottom:1px solid var(--line); font-size:12px; }
.role-line small { color:#666; }

.block-container {max-width: 1440px; width: 100%; padding-left: 3vw; padding-right: 3vw;}
[data-testid="stSidebar"] h1 {font-family:Georgia,serif;font-weight:400;letter-spacing:-.04em;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:7px 0;}
h2 {font-family:Georgia,serif !important;font-weight:400 !important;letter-spacing:-.035em;}
.empty-item {aspect-ratio:4/5;display:flex;align-items:center;justify-content:center;border:1px dashed #c8c4ba;color:#777;font-size:11px;letter-spacing:.12em;background:#efeee9;}
.look-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(105px,1fr));gap:12px;padding:18px;background:#eeece5;border:1px solid #dedbd2;}
.look-item {min-width:0;text-align:center;animation:chroma-arrive .65s both;}
.look-item img {width:100%;height:clamp(120px,20vw,280px);object-fit:contain;display:block;}
.look-item small {display:block;font-size:10px;letter-spacing:.08em;margin-top:8px;overflow-wrap:anywhere;}
@keyframes chroma-arrive {from{opacity:0;transform:translateY(18px) scale(.96)}to{opacity:1;transform:none}}
@media(prefers-reduced-motion:reduce){.look-item{animation:none}}
.insight {border-left:2px solid #222;padding:14px 18px;background:#eeece5;margin:18px 0;line-height:1.7;}

/* Editorial navigation: scoped to sidebar only. */
[data-testid="stSidebar"] { background:#1e201e; border-right:0; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 1.6rem 1.1rem; }
[data-testid="stSidebar"] * { color:#f4f1e9; }
[data-testid="stSidebar"] .nav-brand {font-family:Georgia,serif;font-size:clamp(34px,3.2vw,52px);letter-spacing:-.075em;line-height:1;white-space:nowrap;}
[data-testid="stSidebar"] .nav-brand span {color:#c3ad8c;}
[data-testid="stSidebar"] .nav-tag {font-size:9px;letter-spacing:.16em;color:#b8b6ac;margin-top:12px;line-height:1.7;}
[data-testid="stSidebar"] .nav-rule {height:1px;background:#454640;margin:24px 0 18px;}
[data-testid="stSidebar"] .nav-index {font-size:10px;letter-spacing:.18em;color:#a8a99e;margin-bottom:8px;}
[data-testid="stSidebar"] .stButton > button {width:100%!important;min-height:72px;padding:12px 14px;justify-content:flex-start;text-align:left;border:1px solid transparent;border-radius:0;background:transparent;color:#efede5;box-shadow:none;letter-spacing:0;transition:background .18s ease;}
[data-testid="stSidebar"] .stButton > button p {text-align:left;font-size:12px;line-height:1.45;color:#efede5!important;margin:0;}
[data-testid="stSidebar"] .stButton > button p:first-child {font-family:Georgia,serif;font-size:17px;}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {background:#f2efe6;border-color:#f2efe6;}
[data-testid="stSidebar"] .stButton > button[kind="primary"] * {color:#222!important;}
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {background:#353831;border-color:#56584f;}
[data-testid="stSidebar"] .stButton > button:focus-visible {outline:2px solid #c3ad8c;outline-offset:2px;}
[data-testid="stSidebar"] .nav-edition {font-size:9px;letter-spacing:.14em;line-height:2;color:#a8a99e;}
[data-testid="stSidebar"] .nav-bottom {margin-top:34px;}

.collage-stage {position:relative;width:100%;max-width:720px;aspect-ratio:1000/860;margin:0 auto;background:#eeece5;border:1px solid #dedbd2;overflow:hidden;}
.collage-piece {position:absolute;text-align:center;animation:chroma-arrive .65s both;}
.collage-art {position:relative;width:100%;height:calc(100% - 18px);}
.collage-art img {position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:block;}
.collage-piece small {display:block;height:18px;font-size:10px;letter-spacing:.1em;color:#555;}
.collage-art .color-fade {animation:chroma-color-fade .55s ease both;pointer-events:none;}
@keyframes chroma-color-fade {from{opacity:1}to{opacity:0}}
@media(prefers-reduced-motion:reduce){.collage-piece{animation:none!important}.collage-art .color-fade{display:none}}

/* V9: native upload drop target, not a decorative placeholder. */
[data-testid="stMain"] [data-testid="stFileUploaderDropzone"],
[data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] {
    position:relative; display:flex; align-items:center; justify-content:center;
    min-height:124px; padding:0!important; background:#efeee9!important;
    border:1px dashed #c8c4ba!important; border-radius:2px!important;
    transition:background .18s,border-color .18s;
}
[data-testid="stFileUploaderDropzone"]:hover,
[data-testid="stFileUploaderDropzone"]:focus-within {
    background:#e7e4db!important; border-color:#777368!important;
}
[data-testid="stFileUploaderDropzoneInstructions"] {display:none!important;}
[data-testid="stFileUploaderDropzone"] button {
    position:absolute!important; inset:0!important; width:100%!important;
    height:100%!important; min-height:0!important; margin:0!important;
    padding:0!important; border:0!important; border-radius:0!important;
    background:transparent!important; box-shadow:none!important;
    color:transparent!important; font-size:0!important;
    cursor:pointer; display:flex!important; flex-direction:column;
    align-items:center!important; justify-content:center!important; gap:7px;
}
[data-testid="stFileUploaderDropzone"] button > * {display:none!important;}
[data-testid="stFileUploaderDropzone"] button::before {
    content:"+"; color:#55534d; font:300 30px/1 Georgia,serif;
}
[data-testid="stFileUploaderDropzone"] button::after {
    content:"ADD ITEM"; color:#55534d; font:500 11px/1.4 Arial,sans-serif; letter-spacing:.16em;
}
[data-testid="stFileUploaderDropzone"] button:focus-visible {outline:2px solid #777368;outline-offset:-3px;}
/* In five-column outfit editors, the upload card is the empty garment frame. */
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderDropzone"] {aspect-ratio:4/5; min-height:90px;}
[class*="st-key-chroma_single_"] [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) [data-testid="stFileUploaderDropzone"] {aspect-ratio:auto;min-height:66px;}
[class*="st-key-chroma_single_"] [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) [data-testid="stFileUploaderDropzone"] button::after {content:"REPLACE ITEM";}
/* V14: lighter editorial wordmark with fine divider; the sticky element stays in flow. */
.block-container {padding-top:3rem!important;}
.chroma-sticky-brand {
    background:#F7F6F2!important; padding:0 0 13px;
    border:0; border-bottom:1px solid #D0CDC5; pointer-events:none;
}
.chroma-sticky-brand .brand {
    font-family:"Didot", "Baskerville", "Times New Roman", serif; font-weight:300;
    -webkit-text-stroke:0.4px #F7F6F2;
    font-size:clamp(42px,5.4vw,84px); line-height:1.12;
    letter-spacing:.10em; white-space:nowrap;
    color:#222222; margin:0;
}
[data-testid="stElementContainer"]:has(.chroma-sticky-brand),
.element-container:has(.chroma-sticky-brand) {
    position:sticky!important; top:2.75rem; z-index:50;
    background:#F7F6F2!important; pointer-events:none;
}
/* A little breathing room between the wordmark and the first section. */
[data-testid="stElementContainer"]:has(.chroma-sticky-brand) + *,
.element-container:has(.chroma-sticky-brand) + * {scroll-margin-top:10rem;}
.section-label {line-height:1.5; padding-top:4px;}
@media(max-width:640px){
    .block-container {padding-top:3rem!important;}
    .chroma-sticky-brand {padding:0 0 10px;}
    .chroma-sticky-brand .brand {font-size:clamp(29px,8vw,48px);letter-spacing:.075em;}
}

/* V11: responsive outfit cards and compact native upload controls. */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .chroma-category-title),
[data-testid="stHorizontalBlock"]:has(> [data-testid="column"] .chroma-category-title) {
    flex-wrap:wrap!important; align-items:flex-start!important; gap:14px!important;
}
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .chroma-category-title) > [data-testid="stColumn"],
[data-testid="stHorizontalBlock"]:has(> [data-testid="column"] .chroma-category-title) > [data-testid="column"] {
    flex:1 1 145px!important; min-width:min(145px,100%)!important; max-width:100%!important;
}
.chroma-category-title {font-size:clamp(13px,1.35vw,21px);font-weight:700;line-height:1.25;letter-spacing:.025em;white-space:nowrap;margin:0 0 4px;}
[class*="st-key-chroma_single_"] [data-testid="stFileUploader"] {position:relative;}
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderFile"],
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderFileData"],
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderFileName"],
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderFileSize"],
[class*="st-key-chroma_single_"] [data-testid="stFileUploader"] ul {display:none!important;}
[class*="st-key-chroma_single_"]:has(.chroma-upload-filled) [data-testid="stFileUploaderDropzone"] {aspect-ratio:auto!important;min-height:34px!important;height:34px!important;}
[class*="st-key-chroma_single_"]:has(.chroma-upload-filled) [data-testid="stFileUploaderDropzone"] button::before {display:none!important;}
[class*="st-key-chroma_single_"]:has(.chroma-upload-filled) [data-testid="stFileUploaderDropzone"] button::after {content:"REPLACE ITEM";font-size:9px;letter-spacing:.1em;}
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderDropzone"] {overflow:hidden;}
[class*="st-key-chroma_single_"] [data-testid="stButton"] button {min-height:30px!important;font-size:11px!important;padding:3px 8px!important;}
.chroma-overview {display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:24px 48px;padding:18px 12px;border-bottom:1px solid #dedbd3;margin-bottom:12px;}
.chroma-overview > * {min-width:0;}
.role-line {grid-template-columns:22px minmax(0,1fr) minmax(55px,.65fr) auto;gap:8px;}
.role-line small {overflow-wrap:anywhere;}
@media(max-width:650px){.chroma-overview{gap:10px;padding:10px 0}.chroma-category-title{font-size:14px}}

/* V15: suppress native file metadata in single-item slots, including nested variants. */
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderDropzone"] * { visibility:hidden!important; }
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderDropzone"] button,
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderDropzone"] button::before,
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderDropzone"] button::after { visibility:visible!important; }
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderDropzone"] button {z-index:5!important;}
[class*="st-key-chroma_single_"] [data-testid="stFileUploader"] :is([data-testid*="UploadedFile"],[data-testid*="UploaderFile"],ul):not([data-testid="stFileUploader"]) {display:none!important;}
[class*="st-key-chroma_single_"] [data-testid="stFileUploader"] > div:not(:has([data-testid="stFileUploaderDropzone"])):not([data-testid="stFileUploaderDropzone"]) {display:none!important;}
[class*="st-key-chroma_single_"] [data-testid="stFileUploaderDropzone"] ~ * {display:none!important;}

/* Final editorial polish */
.chroma-category-title {font-weight:500;letter-spacing:.10em;font-size:clamp(12px,1.05vw,16px);}
[data-testid="stMain"] h2 {font-weight:400;line-height:1.14;}
[data-testid="stMain"] [data-testid="stAlert"] {background:#eeece5;border:0;border-left:1px solid #b6b0a4;border-radius:0;}
[data-testid="stMain"] [data-testid="stExpander"] {border-color:#dedbd3;}
[data-testid="stMain"] [data-testid="stDownloadButton"] button {border:1px solid #b6b0a4;border-radius:0;}
.chroma-overview {gap:24px 36px;max-width:780px;margin:0 auto 18px;}
.chroma-edit-summary {display:flex;flex-wrap:wrap;gap:8px 14px;margin:12px 0 20px;}
.chroma-edit-chip {display:flex;align-items:center;gap:7px;font-size:11px;letter-spacing:.035em;}
.chroma-edit-chip i {display:inline-block;width:17px;height:17px;border:1px solid #0002;}
@media(max-width:700px){.chroma-overview{gap:12px}.chroma-edit-summary{gap:8px}}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. 공통 디자인 및 이미지 처리 함수
# ==========================================

ESSENTIALS = tuple(CATEGORIES)
ACCESSORIES = {"목걸이": ("necklace", "NECKLACE", .01), "반지": ("ring", "RING", .003), "팔찌": ("bracelet", "BRACELET", .005), "귀걸이": ("earrings", "EARRINGS", .005), "안경": ("eyewear", "EYEWEAR", .02), "모자": ("headwear", "HEADWEAR", .05), "벨트": ("belt", "BELT", .02), "스카프": ("scarf", "SCARF", .06)}
CATEGORY_KEYS = dict(zip(ESSENTIALS, ["top", "bottom", "outer", "shoes", "bag"]))
CATEGORY_KEYS.update({k:v[0] for k,v in ACCESSORIES.items()})
ENGLISH.update({k:v[1] for k,v in ACCESSORIES.items()})
CATEGORIES.extend(ACCESSORIES)
ACCESSORY_AREAS = {v[0]:v[2] for v in ACCESSORIES.values()}

ROLE_NAMES = {"dominant": "주조색", "secondary": "보조색", "accent": "강조색"}

@lru_cache(maxsize=32)
def default_areas(categories):
    core = tuple(k for k in categories if k not in ACCESSORY_AREAS)
    extra = {k: ACCESSORY_AREAS[k] for k in categories if k in ACCESSORY_AREAS}
    if not extra:
        return estimate_area_ratios(core)
    if core:
        base, method, count = estimate_area_ratios(core)
        ratios = {k:v*(1-sum(extra.values())) for k,v in base.items()}
        ratios.update(extra)
        return ratios, method + " + 액세서리 임시 면적비", count
    total = sum(extra.values())
    return {k:v/total for k,v in extra.items()}, "액세서리 임시 면적비만 사용", 0


def evaluate_outfit(outfit, ratios=None):
    if any(k in ACCESSORIES for k in outfit):
        pair_results = [{"item1":a,"item2":b,"score":float(predict_pair(outfit[a],outfit[b]))} for a,b in combinations(outfit,2)]
        original = {"pair_results":pair_results, "total_score":float(np.mean([p["score"] for p in pair_results]))}
    else:
        original = predict_outfit(outfit)
    colors = {CATEGORY_KEYS[k]: rgb_to_hex(v) for k, v in outfit.items()}
    pairs = {(CATEGORY_KEYS[p["item1"]], CATEGORY_KEYS[p["item2"]]): float(p["score"])
             for p in original["pair_results"]}
    estimated, method, count = default_areas(tuple(colors))
    analysis = analyze_accent_harmony(colors, pairs, area_ratios=ratios if ratios is not None else estimated)
    if ratios is None:
        analysis["area_method"], analysis["sample_count"] = method, count
    return {**original, "total_score": analysis["final_score"], "composition": analysis}


def area_controls(outfit, prefix):
    keys = tuple(CATEGORY_KEYS[k] for k in outfit)
    estimated, method, count = default_areas(keys)
    st.caption(f"면적비 추정: {method} · 표본 {count:,}개 (사진 속 실제 면적은 아님)")
    if not st.checkbox("면적비 직접 조절", key=prefix + str(keys)):
        return None
    values = {}
    for label in outfit:
        key = CATEGORY_KEYS[label]
        values[key] = st.slider(label + " 상대 면적", 0.1, 100.0, max(0.1, round(estimated[key]*100, 1)), key=prefix+key+str(keys))
    total = sum(values.values())
    return {k: v/total for k,v in values.items()}


def show_composition(analysis):
    names = {v:k for k,v in CATEGORY_KEYS.items()}
    palette = palette_ring_html([(names[r.category],r.color,r.area_ratio) for r in analysis["roles"].itertuples(index=False)])
    st.markdown('<div class="chroma-overview">'+ring_html(analysis["final_score"], "COLOR HARMONY INDEX",146)+palette+'</div>',unsafe_allow_html=True)
    labels = {v:k for k,v in CATEGORY_KEYS.items()}
    parts = []
    for row in analysis["roles"].itertuples(index=False):
        parts.append(f'<div class="role-line"><span style="height:24px;background:{row.color};border:1px solid #0002;"></span><span>{labels[row.category]} <small>{row.color}</small></span><span>{ROLE_NAMES[row.role]}</span><strong>{row.area_ratio*100:.2f}%</strong></div>')
    st.markdown(''.join(parts), unsafe_allow_html=True)
    with st.expander("상세 분석 / 평가 방식 비교"):
        items = [("기존 조화도", "basic_score"), ("면적비 반영", "weighted_score"), ("최종 조화도", "final_score")]
        st.markdown('<div style="display:flex;justify-content:center;flex-wrap:wrap;gap:24px;">'+''.join(ring_html(analysis[key],label,92) for label,key in items)+'</div>',unsafe_allow_html=True)
        if analysis["accent_effect"] is not None:
            st.caption(f"강조색 효과 {analysis['accent_effect']:.2f}점 · 유효 반영 비중 {analysis['accent_weight']*100:.2f}%")
    st.caption("최종 점수는 ML 예측과 실험적 배색 규칙을 결합한 지표입니다.")


def recommend_outfits(wardrobe, top_k=5):
    active = {k:v for k,v in wardrobe.items() if v}
    count = prod(len(v) for v in active.values())
    if count > 3000:
        raise ValueError("조합이 3,000개를 초과합니다. 등록 의류 수를 줄여 주세요.")
    results = []
    for items in product(*active.values()):
        selected = dict(zip(active, items))
        result = evaluate_outfit({k:v["rgb"] for k,v in selected.items()})
        results.append({"outfit":selected,"score":result["total_score"]})
    results.sort(key=lambda x:x["score"], reverse=True)
    return {"total_combinations":count,"recommendations":results[:top_k]}


def simulate_color(outfit, category, rgb, ratios=None):
    modified = {**outfit, category:rgb}
    before = evaluate_outfit(outfit, ratios)["total_score"]
    after = evaluate_outfit(modified, ratios)["total_score"]
    return {"original_outfit":outfit,"modified_outfit":modified,"before_score":before,"after_score":after,"difference":after-before}


def compare_colors(outfit, category, colors, ratios=None):
    results = []
    for name, rgb in colors.items():
        result = simulate_color(outfit, category, rgb, ratios)
        results.append({"color_name":name,"rgb":rgb,"score":result["after_score"],"difference":result["difference"]})
    return sorted(results,key=lambda x:x["score"],reverse=True)


@st.cache_data(show_spinner=False)
def editorial_image(image_bytes):
    with Image.open(BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        image.thumbnail((480, 600), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (480, 600), "#EFEEE9")
        canvas.paste(image, ((480-image.width)//2, (600-image.height)//2), image)
        return canvas



# Visual previews are independent of the scoring model.
@st.cache_data(show_spinner=False, max_entries=128)
def mask_source(image_bytes):
    with Image.open(BytesIO(image_bytes)) as source:
        original = ImageOps.exif_transpose(source).convert("RGBA")
        original.thumbnail((750, 750), Image.Resampling.LANCZOS)
    return original


def color_region_alpha(original, rgb, mode="color"):
    """Experimental Lab color mask, with adjustable tolerance presets."""
    from scipy.ndimage import label, gaussian_filter
    lab = rgb2lab(np.asarray(original.convert("RGB"))/255.0)
    ref = rgb2lab(np.asarray(rgb,dtype=float).reshape(1,1,3)/255.0)[0,0]
    chroma = np.linalg.norm(ref[1:])
    tolerance = {"color_narrow": 17., "color": 28., "color_wide": 42.}[mode]
    # Emphasize chromatic similarity; allow brightness variation due to shading.
    diff = lab - ref
    diff[:,:,0] *= .55 if chroma >= 18 else 1.0
    distance = np.linalg.norm(diff, axis=2)
    candidate = distance <= tolerance
    if chroma >= 18:
        pixel_chroma = np.linalg.norm(lab[:,:,1:], axis=2)
        cosine = (lab[:,:,1:] @ ref[1:]) / np.maximum(pixel_chroma*chroma, 1e-6)
        candidate &= (cosine >= .80) & (pixel_chroma >= max(8., chroma*.23))
    source_alpha = np.asarray(original.getchannel("A"))
    candidate &= source_alpha > 0
    labels, count = label(candidate, structure=np.ones((3,3), dtype=int))
    sizes = np.bincount(labels.ravel(), minlength=count+1)
    sizes[0] = 0
    if not count or sizes.max() < 12:
        raise ValueError("No reliable color region")
    # Keep meaningful connected regions (including disconnected accessories).
    keep = sizes >= max(6, sizes.max()*.012)
    keep[0] = False
    mask = keep[labels]
    # Do not fill holes: handles, rings, and eyewear often have real openings.
    alpha = np.uint8(np.clip(gaussian_filter(mask.astype(float), .55)*255,0,255))
    return np.minimum(alpha, source_alpha)


@st.cache_data(show_spinner=False, max_entries=128)
def garment_png(image_bytes, category, mode="auto", rgb=None):
    original = mask_source(image_bytes)
    if mode == "original":
        return original, True
    try:
        if mode in ("color", "color_narrow", "color_wide") and rgb is not None:
            alpha = color_region_alpha(original, rgb, mode)
        elif original.getchannel("A").getextrema()[0] < 250:
            return original, True
        else:
            from rembg import remove
            segmented = remove(original, session=general_session()).convert("RGBA")
            if segmented.size != original.size:
                raise ValueError("Segmentation size mismatch")
            alpha = np.minimum(np.asarray(segmented.getchannel("A")), np.asarray(original.getchannel("A")))
        if np.count_nonzero(alpha > 128) < 12:
            raise ValueError("Empty segmentation")
        # Always retain the original coordinate system and source RGB.
        image = original.copy()
        image.putalpha(Image.fromarray(alpha))
        return image, True
    except Exception:
        return original, False

@st.cache_resource(show_spinner=False)
def general_session():
    from rembg import new_session
    return new_session("u2net")

@st.cache_data(show_spinner=False, max_entries=128)
def recolor_garment(image, original_rgb, target_rgb):
    if tuple(original_rgb) == tuple(target_rgb):
        return image
    rgba = np.asarray(image.convert("RGBA")).copy()
    lab = rgb2lab(rgba[:,:,:3] / 255.0)
    old = rgb2lab(np.asarray(original_rgb, dtype=float).reshape(1,1,3)/255)[0,0]
    new = rgb2lab(np.asarray(target_rgb, dtype=float).reshape(1,1,3)/255)[0,0]
    # Preserve local shading; preferentially recolor pixels close to the selected hue.
    dist = np.linalg.norm(lab-old, axis=2)
    strength = np.exp(-0.5*(dist/32.0)**2)[...,None]
    changed = lab + strength*(new-old)
    changed[:,:,0] = np.clip(changed[:,:,0],0,100)
    rgba[:,:,:3] = np.round(np.clip(lab2rgb(changed),0,1)*255).astype(np.uint8)
    return Image.fromarray(rgba)

# The component is bundled in this Python file. No extra pip package is needed.
ERASER_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;font:13px Arial,sans-serif;color:#222;background:#f7f6f2}
.tools{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 0}button{border:1px solid #b9b6ae;background:#f7f6f2;color:#222;padding:8px 12px;cursor:pointer}button.save,button[aria-pressed="true"]{background:#222;color:white}button:disabled{opacity:.45}canvas{display:block;max-width:100%;height:auto;margin:auto;touch-action:none;cursor:crosshair;background-color:#fff;background-image:conic-gradient(#ddd 25%,#fff 0 50%,#ddd 0 75%,#fff 0);background-size:16px 16px}#status{font-size:12px;color:#555;min-height:20px;padding:5px 0}
</style></head><body><div class="tools"><label>Brush / <span id="sizeText">24</span> px <input id="size" type="range" min="4" max="100" value="24"></label><button id="eraseMode" aria-pressed="true">Erase</button><button id="restoreMode" aria-pressed="false">Restore</button><button id="undo">Undo</button><button id="reset">Reset</button><button class="save" id="apply">Apply mask</button></div><canvas id="canvas"></canvas><div id="status">Erase / Restore · Apply mask to save.</div><script>
const send=(type,extra={})=>window.parent.postMessage({isStreamlitMessage:true,type,...extra},'*');
const canvas=document.getElementById('canvas'), ctx=canvas.getContext('2d'), size=document.getElementById('size'), status=document.getElementById('status');
let token=null,base=null,source=null,tool="erase",history=[],drawing=false,last=null,ready=false,loadSerial=0;
const height=()=>send('streamlit:setFrameHeight',{height:Math.ceil(document.body.getBoundingClientRect().height)+8});
const buttons=()=>{document.getElementById('undo').disabled=!ready||!history.length;document.getElementById('reset').disabled=!ready;document.getElementById('apply').disabled=!ready;};
function load(src){return new Promise((resolve,reject)=>{let im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src=src;});}
window.addEventListener('message',async e=>{if(e.source!==window.parent||e.data.type!=='streamlit:render')return;const a=e.data.args||{};if(token===a.token){height();return;}token=a.token;const serial=++loadSerial;ready=false;buttons();try{const [original,current,full]=await Promise.all([load(a.original),load(a.current||a.original),load(a.source||a.original)]);if(serial!==loadSerial)return;base=original;source=full;canvas.width=base.width;canvas.height=base.height;canvas.style.width=Math.min(base.width,520)+'px';ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(current,0,0);history=[];ready=true;status.textContent='Erase / Restore · Apply mask to save.';buttons();height();}catch(err){status.textContent='Image could not be loaded.';height();}});
function snapshot(){history.push(ctx.getImageData(0,0,canvas.width,canvas.height));if(history.length>12)history.shift();buttons();}
function point(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];}
const brush=document.createElement('canvas'), brushCtx=brush.getContext('2d');
function paint(a,b){
  if(brush.width!==canvas.width||brush.height!==canvas.height){brush.width=canvas.width;brush.height=canvas.height;}
  brushCtx.clearRect(0,0,brush.width,brush.height);brushCtx.globalCompositeOperation='source-over';
  brushCtx.strokeStyle='#000';brushCtx.fillStyle='#000';brushCtx.lineWidth=+size.value;brushCtx.lineCap='round';
  brushCtx.beginPath();brushCtx.moveTo(...a);brushCtx.lineTo(...b);brushCtx.stroke();
  brushCtx.beginPath();brushCtx.arc(b[0],b[1],+size.value/2,0,Math.PI*2);brushCtx.fill();
  ctx.save();
  if(tool==='restore'){
    brushCtx.globalCompositeOperation='source-in';brushCtx.drawImage(source,0,0);brushCtx.globalCompositeOperation='source-over';
    ctx.globalCompositeOperation='source-over';ctx.drawImage(brush,0,0);
  }else{ctx.globalCompositeOperation='destination-out';ctx.drawImage(brush,0,0);}
  ctx.restore();
}
function selectTool(mode){tool=mode;document.getElementById('eraseMode').setAttribute('aria-pressed',String(mode==='erase'));document.getElementById('restoreMode').setAttribute('aria-pressed',String(mode==='restore'));}
document.getElementById('eraseMode').onclick=()=>selectTool('erase');
document.getElementById('restoreMode').onclick=()=>selectTool('restore');
canvas.addEventListener('pointerdown',e=>{if(!ready||drawing)return;e.preventDefault();canvas.setPointerCapture(e.pointerId);snapshot();drawing=true;last=point(e);paint(last,last);status.textContent='Unsaved edits · click Apply mask.';});
canvas.addEventListener('pointermove',e=>{if(!drawing)return;const p=point(e);paint(last,p);last=p;});
for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,()=>{drawing=false;last=null;});
size.oninput=()=>document.getElementById('sizeText').textContent=size.value;
document.getElementById('undo').onclick=()=>{if(history.length){ctx.putImageData(history.pop(),0,0);status.textContent='Unsaved edits · click Apply mask.';buttons();}};
document.getElementById('reset').onclick=()=>{if(!ready)return;snapshot();ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0);status.textContent='Reset · click Apply mask to save.';};
document.getElementById('apply').onclick=()=>{if(!ready)return;const value=canvas.toDataURL('image/png');status.textContent='Mask applied.';send('streamlit:setComponentValue',{value:{token,png:value},dataType:'json'});};
buttons();send('streamlit:componentReady',{apiVersion:1});height();new ResizeObserver(height).observe(document.body);
</script></body></html>"""


def eraser_component():
    # A deterministic private temporary directory; the app is still a single .py file.
    folder = Path(tempfile.gettempdir()) / ("chroma_eraser_" + hashlib.sha256(ERASER_HTML.encode()).hexdigest()[:16])
    folder.mkdir(mode=0o700, exist_ok=True)
    html_file = folder / "index.html"
    if not html_file.exists():
        html_file.write_text(ERASER_HTML, encoding="utf-8")
    return components.declare_component("chroma_mask_eraser", path=str(folder))


def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def png_url(image):
    return "data:image/png;base64," + base64.b64encode(png_bytes(image)).decode("ascii")


def color_transition_url(previous, current):
    """One-shot animated PNG; final frame stays on the new color."""
    previous = previous.convert("RGBA")
    current = current.convert("RGBA")
    if previous.size != current.size:
        return png_url(current)
    # Keep the animation payload modest; preserve alpha and garment proportions.
    previous.thumbnail((480, 480), Image.Resampling.LANCZOS)
    current.thumbnail((480, 480), Image.Resampling.LANCZOS)
    if previous.tobytes() == current.tobytes():
        return png_url(current)
    frames = []
    for i in range(12):
        t = i / 11
        eased = t*t*(3-2*t)
        frames.append(Image.blend(previous, current, eased))
    buffer = BytesIO()
    frames[0].save(buffer, format="PNG", save_all=True,
                   append_images=frames[1:], duration=[50]*11+[100],
                   loop=1, disposal=0, blend=0)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def mask_id(image_bytes, category, mode, rgb):
    return hashlib.sha256(image_bytes + repr(("full-mask-v2", category, mode, tuple(rgb))).encode()).hexdigest()


def edited_garment(image_bytes, category, mode, rgb):
    image, ok = garment_png(image_bytes, category, mode, tuple(rgb))
    token = mask_id(image_bytes, category, mode, rgb)
    saved = st.session_state.get("chroma_mask_" + token)
    if saved:
        with Image.open(BytesIO(saved)) as edited:
            image = edited.convert("RGBA")
        ok = True
    return image, ok


def mask_editor(images, outfit, modes, prefix):
    labels = [label for label in outfit if label in images]
    if not labels:
        return
    with st.expander("MASK STUDIO / 지우기 · 복원", expanded=False):
        label = st.selectbox("편집할 의류", ["편집 안 함"] + labels, key=prefix + "_mask_select")
        if label not in labels:
            st.caption("남은 배경을 지우거나 자동 분리에서 사라진 부분을 복원할 수 있습니다.")
            return
        rgb = tuple(outfit[label]); mode = modes.get(label, "auto")
        original, _ = garment_png(images[label], label, mode, rgb)
        source = mask_source(images[label])
        token = mask_id(images[label], label, mode, rgb)
        current, _ = edited_garment(images[label], label, mode, rgb)
        st.caption("Erase: 지우기 · Restore: 원본 사진에서 복원 · Undo: 되돌리기 · Reset: 자동 분리 상태 · Apply mask: 저장. 원본 사진과 조화도는 변경되지 않습니다.")
        try:
            value = eraser_component()(original=png_url(original), source=png_url(source), current=png_url(current), token=token,
                                       key=prefix + "_eraser_" + token, default=None)
            if isinstance(value, dict) and value.get("token") == token:
                encoded = value.get("png", "")
                if isinstance(encoded, str) and encoded.startswith("data:image/png;base64,") and len(encoded) < 12000000:
                    raw = base64.b64decode(encoded.split(",", 1)[1], validate=True)
                    with Image.open(BytesIO(raw)) as opened:
                        if opened.size != original.size:
                            raise ValueError("마스크 크기가 일치하지 않습니다.")
                        alpha = np.asarray(opened.convert("RGBA").getchannel("A"))
                    # Only alpha is accepted; RGB comes from the full source photo.
                    edited = source.copy()
                    alpha = np.minimum(alpha, np.asarray(source.getchannel("A")))
                    edited.putalpha(Image.fromarray(alpha))
                    if not edited.getchannel("A").getbbox():
                        st.warning("의류가 모두 지워졌습니다. Undo 또는 Reset을 눌러 주세요.")
                    else:
                        applied_key = prefix + "_applied_" + token
                        digest = hashlib.sha256(raw).hexdigest()
                        if st.session_state.get(applied_key) != digest:
                            st.session_state["chroma_mask_" + token] = png_bytes(edited)
                            st.session_state[applied_key] = digest
        except Exception as exc:
            st.warning(f"마스크 편집기를 사용할 수 없습니다: {exc}")


def collage_layout(categories):
    # Shared coordinates (1000 x 860) for the web stage and exported PNG.
    categories = list(categories)
    main = [k for k in ("상의", "하의") if k in categories]
    other = [k for k in ("아우터", "가방", "신발") if k in categories]
    slots = {}
    if len(main) == 2:
        x = 300 if other else 240
        w = 400 if other else 520
        slots["상의"] = (x, 25, w, 390)
        slots["하의"] = (x, 425, w, 410)
        side = {"아우터":(15, 75, 280, 560), "가방":(705, 145, 280, 320), "신발":(705, 535, 280, 285)}
        if other == ["신발"] or other == ["가방"]:
            side[other[0]] = (705, 280, 280, 330)
        for k in other: slots[k] = side[k]
    elif len(main) == 1:
        slots[main[0]] = (45, 40, 510, 780)
        h = 780 // max(1, len(other))
        for i, k in enumerate(other): slots[k] = (570, 40+i*h, 385, h-12)
    else:
        w = 940 // max(1, len(other))
        for i,k in enumerate(other): slots[k] = (30+i*w, 110, w-12, 640)
    extras = [k for k in categories if k in ACCESSORIES]
    if extras:
        slots = {k:(x, round(y*.74), w, round(h*.74)) for k,(x,y,w,h) in slots.items()}
        cols = min(4, len(extras))
        rows = (len(extras)+cols-1)//cols
        w = 960//cols
        h = 220//rows
        for i,k in enumerate(extras):
            slots[k] = (20+(i%cols)*w, 635+(i//cols)*h, w-10, h-4)
    return slots


def prepare_collage(images, outfit, modes=None, target=None, targets=None):
    targets = dict(targets or {})
    if target is not None:
        targets[target[0]] = target[1]
    cutouts, failed = {}, []
    for category, rgb in outfit.items():
        if category not in images: continue
        image, ok = edited_garment(images[category], category, (modes or {}).get(category, "auto"), rgb)
        if not ok: failed.append(category)
        if category in targets and ok:
            image = recolor_garment(image, rgb, targets[category])
        cutouts[category] = image
    return cutouts, failed


def crop_alpha(image):
    box = image.getchannel("A").getbbox()
    return image.crop(box) if box else image


def export_lookbook(cutouts, outfit, rank=1, score=None, ratios=None):
    canvas = Image.new("RGBA", (1100, 1140), "#F7F6F2")
    draw = ImageDraw.Draw(canvas)
    def font(size, serif=False):
        names = (["/System/Library/Fonts/Supplemental/Georgia.ttf", "DejaVuSerif.ttf"] if serif else ["/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"])
        for name in names:
            try: return ImageFont.truetype(name, size)
            except OSError: pass
        return ImageFont.load_default()
    draw.text((50, 22), "CHROMA.", fill="#222222", font=font(58, True))
    draw.text((52, 94), f"THE PERSONAL EDIT / LOOK {rank:02d}", fill="#555555", font=font(19))
    if score is not None: draw.text((1050, 42), f"{score:.2f} / 100", anchor="ra", fill="#222222", font=font(30))
    draw.rectangle((50, 135, 1049, 994), fill="#EEECE5", outline="#D9D6CE")
    for category, (x,y,w,h) in collage_layout(cutouts).items():
        im = crop_alpha(cutouts[category]).copy()
        im.thumbnail((w, h-26), Image.Resampling.LANCZOS)
        canvas.alpha_composite(im, (50+x+(w-im.width)//2, 135+y+(h-26-im.height)//2))
        draw.text((50+x+w//2, 135+y+h-22), ENGLISH[category], anchor="mt", fill="#555555", font=font(15))
    if ratios is None: ratios, _, _ = default_areas(tuple(CATEGORY_KEYS[k] for k in outfit))
    x = 50
    for i,(k,rgb) in enumerate(outfit.items()):
        end = 1050 if i == len(outfit)-1 else x+round(1000*ratios[CATEGORY_KEYS[k]])
        draw.rectangle((x, 1020, max(x,end-1), 1053), fill=tuple(int(v) for v in rgb))
        x = end
    draw.text((50, 1080), "COLOR COMPOSITION / CURATED BY CHROMA.", fill="#555555", font=font(16))
    return png_bytes(canvas.convert("RGB"))


def lookbook(images, outfit, target=None, animate=True, allow_recolor=None, modes=None, previous_target=None, targets=None, previous_targets=None):
    targets = dict(targets or {})
    previous_targets = dict(previous_targets or {})
    if target is not None:
        targets[target[0]] = target[1]
        if previous_target is not None:
            previous_targets[target[0]] = previous_target
    cutouts, failed = prepare_collage(images, outfit, modes, targets=targets)
    slots = collage_layout(cutouts)
    parts = ['<div class="collage-stage">']
    for idx,(category,image) in enumerate(cutouts.items()):
        x,y,w,h = slots[category]
        css = f"left:{x/10}%;top:{y/8.6}%;width:{w/10}%;height:{h/8.6}%;" + (f"animation-delay:{idx*.12:.2f}s;" if animate else "animation:none;")
        image = crop_alpha(image)
        source = png_url(image)
        if category in targets and category not in failed and category in previous_targets and tuple(previous_targets[category]) != tuple(targets[category]):
            old, _ = edited_garment(images[category], category, (modes or {}).get(category,"auto"), outfit[category])
            old = crop_alpha(recolor_garment(old, outfit[category], previous_targets[category]))
            source = color_transition_url(old, image)
        parts.append(f'<div class="collage-piece" style="{css}"><div class="collage-art"><img alt="{escape(category)}" src="{source}">')
        parts.append(f'</div><small>{escape(ENGLISH[category])}</small></div>')
    st.markdown(''.join(parts)+'</div>', unsafe_allow_html=True)
    if failed:
        st.caption("배경 분리 실패 · 원본 사진 표시: " + ", ".join(failed) + " (분리 방식을 변경하거나 수동 지우개를 사용하세요)")
    return cutouts


def empty_item():
    st.markdown('<div class="empty-item">+ &nbsp; ADD ITEM</div>',unsafe_allow_html=True)

def styling_insight(analysis):
    roles = analysis["roles"]
    labels = {v:k for k,v in CATEGORY_KEYS.items()}
    dominant = [labels[x] for x in roles.loc[roles.role=="dominant","category"]]
    accents = [labels[x] for x in roles.loc[roles.role=="accent","category"]]
    delta = analysis["final_score"]-analysis["basic_score"]
    description = f"{', '.join(dominant)}이(가) 가장 넓은 추정 면적을 차지합니다. "
    description += (f"{', '.join(accents)}은(는) 면적·크로마·색차 기준상 강조색으로 분류됩니다. " if accents else "현재 규칙상 강조색으로 분류된 의류는 없습니다. ")
    description += "면적과 강조 효과를 함께 반영한 최종 평가입니다."
    st.markdown(f'<div class="insight"><small>STYLING INSIGHT / RULE-BASED</small><br>{escape(description)}</div>',unsafe_allow_html=True)


def ring_html(score, label="", size=110):
    score = float(score)
    sweep = max(0, min(100, score))
    return (f'<div style="text-align:center;min-width:0;">'
            f'<div style="width:{size}px;max-width:100%;aspect-ratio:1;margin:0 auto;'
            f'border-radius:50%;background:conic-gradient(#222222 {sweep:.4f}%,#E3E0D8 0);'
            f'display:grid;place-items:center;">'
            f'<div style="width:84%;height:84%;border-radius:50%;background:#F7F6F2;'
            f'display:flex;flex-direction:column;align-items:center;justify-content:center;">'
            f'<strong style="font-size:{size*0.23:.0f}px;line-height:1.1;letter-spacing:-1px;color:#222;">{score:.2f}</strong>'
            '<span style="font-size:10px;color:#777;">/ 100</span></div></div>'
            f'<div style="font-size:11px;margin-top:8px;color:#555;">{escape(label)}</div></div>')


def palette_ring_html(entries):
    total = sum(v for _,_,v in entries)
    stops, legend = [], []
    start = 0.0
    for label, color, value in entries:
        end = start + 100*value/total
        stops.append(f'{color} {start:.6f}% {end:.6f}%')
        legend.append(f'<div style="display:flex;align-items:center;gap:8px;font-size:12px;color:#333;">'
                      f'<span style="width:14px;height:14px;background:{color};border:1px solid #0002;"></span>'
                      f'<span>{escape(label)} · {color}</span><strong>{100*value/total:.1f}%</strong></div>')
        start = end
    return ('<div style="display:flex;align-items:center;justify-content:center;flex-wrap:wrap;gap:22px;margin:16px 0;">'
            f'<div style="width:116px;height:116px;border-radius:50%;background:conic-gradient({",".join(stops)});display:grid;place-items:center;">'
            '<div style="width:72%;height:72%;border-radius:50%;background:#F7F6F2;display:grid;place-items:center;font-size:10px;color:#555;letter-spacing:1px;">PALETTE</div></div>'
            '<div style="display:grid;gap:7px;">'+''.join(legend)+'</div></div>')


def show_palette(outfit, ratios=None):
    if ratios is None:
        ratios, _, _ = default_areas(tuple(CATEGORY_KEYS[k] for k in outfit))
    entries = [(k, rgb_to_hex(v), ratios[CATEGORY_KEYS[k]]) for k,v in outfit.items()]
    st.markdown(palette_ring_html(entries), unsafe_allow_html=True)


def show_pair_chart(pair_df, outfit):
    parts = ['<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:20px 12px;margin:18px 0;">']
    for _, pair in pair_df.iterrows():
        item1, item2 = pair['item1'], pair['item2']
        c1,c2 = rgb_to_hex(outfit[item1]),rgb_to_hex(outfit[item2])
        parts.append('<div style="text-align:center;padding:12px 4px;border:1px solid #E3E0D8;">'+ring_html(pair['score'],f'{item1} + {item2}',86)+f'<div style="display:flex;justify-content:center;gap:4px;margin-top:8px;"><span style="width:14px;height:14px;background:{c1};border:1px solid #0002;"></span><span style="width:14px;height:14px;background:{c2};border:1px solid #0002;"></span></div></div>')
    st.markdown(''.join(parts)+'</div>',unsafe_allow_html=True)


def show_score(score):
    st.markdown(ring_html(score,"COLOR HARMONY SCORE",146),unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_extract_palette(image_bytes):

    return extract_color_palette(
        BytesIO(image_bytes),
        n_colors=5
    )


@st.dialog("분석 영역 지정", width="large")
def open_crop_dialog(image_bytes, widget_key):

    image = Image.open(BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # 편집 화면에 맞게 이미지 크기 제한
    image.thumbnail((550, 550))

    st.caption(
        "사각형을 드래그하여 분석할 영역을 지정하세요."
    )

    cropped = st_cropper(
        image,
        realtime_update=True,
        box_color="#D33B48",
        aspect_ratio=None,
        return_type="image",
        key=f"dialog_cropper_{widget_key}"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "취소",
            key=f"cancel_{widget_key}"
        ):
            st.rerun()

    with col2:

        if st.button(
            "분석 영역 적용",
            key=f"apply_{widget_key}"
        ):

            if cropped is not None:

                buffer = BytesIO()

                cropped.save(
                    buffer,
                    format="PNG"
                )

                st.session_state[
                    f"cropped_{widget_key}"
                ] = buffer.getvalue()

                st.rerun()



def single_item_upload(category, prefix):
    slot = f"{prefix}_{CATEGORY_KEYS[category]}"
    generation_key = f"upload_generation_{slot}"
    generation = st.session_state.get(generation_key, 0)
    st.markdown(f'<div class="chroma-category-title">{escape("OUTER" if category == "아우터" else ENGLISH[category])}</div>', unsafe_allow_html=True)
    with st.container(key=f"chroma_single_{slot}"):
        preview = st.empty()
        uploaded = st.file_uploader(category, type=["jpg", "jpeg", "png"], key=f"upload_{slot}_{generation}", label_visibility="collapsed")
        if uploaded is not None:
            preview.image(editorial_image(uploaded.getvalue()), use_container_width=True)
            st.markdown('<span class="chroma-upload-filled" style="display:none" aria-hidden="true"></span>', unsafe_allow_html=True)
            if st.button("REMOVE ITEM", key=f"remove_{slot}"):
                st.session_state[generation_key] = generation + 1
                st.rerun()
    return uploaded


def process_upload(uploaded_file, key, show_image=True):

    image_bytes = uploaded_file.getvalue()

    image_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()[:16]

    widget_key = f"{key}_{image_hash}"

    image = Image.open(
        BytesIO(image_bytes)
    )

    image = ImageOps.exif_transpose(image)

    if show_image:
        st.image(editorial_image(image_bytes), use_container_width=True)

    analysis_bytes = image_bytes

    # ======================================
    # 1. 사용자 분석 영역 지정
    # ======================================




    
    # ======================================
    # 1. 팝업 기반 분석 영역 지정
    # ======================================

    crop_key = f"cropped_{widget_key}"

    if st.button(
        "분석 영역 설정",
        key=f"edit_crop_{widget_key}"
    ):

        open_crop_dialog(
            image_bytes,
            widget_key
        )

    if crop_key in st.session_state:

        analysis_bytes = st.session_state[
            crop_key
        ]

        with st.expander("선택된 분석 영역"):

            st.image(
                Image.open(
                    BytesIO(analysis_bytes)
                ),
                use_container_width=True
            )

        if st.button(
            "분석 영역 초기화",
            key=f"reset_crop_{widget_key}"
        ):

            del st.session_state[crop_key]

            st.rerun()



    # ======================================
    # 2. K-means 색상 팔레트 추출
    # ======================================

    try:

        palette = cached_extract_palette(
            analysis_bytes
        )

    except Exception as error:

        st.warning(
            "자동 색상 추출에 실패했습니다."
        )

        st.caption(str(error))

        palette = [{
            "rgb": (128, 128, 128),
            "hex": "#808080",
            "ratio": 1.0,
            "percentage": 100.0
        }]

    analysis_hash = hashlib.sha256(
        analysis_bytes
    ).hexdigest()[:16]

    st.caption("EXTRACTED COLORS")

    # ======================================
    # 3. 색상 비율 시각화
    # ======================================

    palette_html = (
        '<div style="display:flex;'
        'height:30px;'
        'border-radius:4px;'
        'overflow:hidden;">'
    )

    for color in palette:

        palette_html += (
            f'<div style="'
            f'background:{color["hex"]};'
            f'width:{color["ratio"] * 100}%;'
            f'"></div>'
        )

    palette_html += "</div>"

    st.markdown(
        palette_html,
        unsafe_allow_html=True
    )

    # ======================================
    # 4. 대표 색상 선택
    # ======================================

    with st.expander("추출 색상 상세 정보"):

        for index, color in enumerate(
            palette, 1
        ):

            c1, c2 = st.columns([1, 3])

            with c1:

                st.markdown(
                    f'<div style="'
                    f'background:{color["hex"]};'
                    f'height:35px;'
                    f'border-radius:3px;'
                    f'border:1px solid #CCCCCC;'
                    f'"></div>',
                    unsafe_allow_html=True
                )

            with c2:

                st.write(
                    f'{color["hex"]} / '
                    f'{color["percentage"]:.1f}%'
                )

    selected_index = st.selectbox(
        "분석에 사용할 색상",
        options=list(range(len(palette))),
        format_func=lambda i: (
            f'{palette[i]["hex"]} '
            f'({palette[i]["percentage"]:.1f}%)'
        ),
        key=(
            f"palette_{widget_key}_"
            f"{analysis_hash}"
        )
    )

    default_color = palette[
        selected_index
    ]["hex"]

    # ======================================
    # 5. 대표 색상 수동 수정
    # ======================================

    selected_color = st.color_picker(
        "대표 색상 수정",
        value=default_color,
        key=(
            f"manual_{widget_key}_"
            f"{analysis_hash}_{selected_index}"
        )
    )

    st.caption(selected_color.upper())

    return hex_to_rgb(selected_color)





def upload_outfit(prefix):
    outfit, images = {}, {}
    def group(categories):
        for col, category in zip(st.columns(len(categories)), categories):
            with col:
                uploaded = single_item_upload(category, prefix)
                if uploaded is not None:
                    outfit[category] = process_upload(uploaded, f"{prefix}_color_{category}", show_image=False)
                    images[category] = uploaded.getvalue()
    group(ESSENTIALS)
    with st.expander("02 / THE DETAILS — Accessories", expanded=False):
        st.caption("선택 사항 · 액세서리 면적비는 실험적 기본값입니다.")
        group(tuple(ACCESSORIES)[:4])
        group(tuple(ACCESSORIES)[4:])
    return outfit, images


# ==========================================
# 5. 브랜드 헤더
# ==========================================

st.markdown(
    '<div class="chroma-sticky-brand"><div class="brand">CHROMA.</div></div>',
    unsafe_allow_html=True
)

# ==========================================
# 6. 사이드바 메뉴
# ==========================================

NAV_ITEMS = [
    ("01. 색상 조화도 분석", "01", "The Analysis", "색상 조화도 분석"),
    ("02. AI 코디 추천", "02", "The Lookbook", "AI 코디 추천"),
    ("03. 컬러 시뮬레이션", "03", "Color Studio", "컬러 시뮬레이션"),
    ("04. 프로젝트 정보", "04", "About", "프로젝트 정보"),
]
if st.session_state.get("chroma_page") not in [x[0] for x in NAV_ITEMS]:
    st.session_state["chroma_page"] = NAV_ITEMS[0][0]

with st.sidebar:
    st.markdown('<div class="nav-brand">CHROMA<span>.</span></div><div class="nav-tag">THE PERSONAL STYLING EDIT</div><div class="nav-rule"></div><div class="nav-index">INDEX / 01 — 04</div>', unsafe_allow_html=True)
    for page, number, english, korean in NAV_ITEMS:
        active = st.session_state["chroma_page"] == page
        if st.button(f"{number}   {english}\n\n{korean}", key=f"chroma_nav_{number}", type="primary" if active else "secondary", use_container_width=True):
            st.session_state["chroma_page"] = page
            st.rerun()
    st.markdown('<div class="nav-rule nav-bottom"></div><div class="nav-edition">STUDIO / 2026<br>COLOR · FORM · PERSONAL STYLE</div>', unsafe_allow_html=True)

menu = st.session_state["chroma_page"]


# ==========================================
# 7. 기능 1 - 색상 조화도 분석
# ==========================================

if menu == "01. 색상 조화도 분석":

    st.markdown(
        '<div class="section-label">'
        '01 / ANALYZE'
        '</div>',
        unsafe_allow_html=True
    )

    st.header("Your outfit.")

    st.write(
        "분석하고 싶은 의류 사진을 등록하세요. "
        "최소 두 종류의 의류가 필요합니다. ADD ITEM에 사진을 드래그하거나 클릭하세요."
    )

    outfit, outfit_images = upload_outfit("analyze")

    st.divider()

    if len(outfit) >= 2:

        if st.button(
            "ANALYZE COLOR HARMONY",
            key="analyze_button"
        ):

            st.session_state[
                "analyzed_outfit"
            ] = outfit.copy()
            st.session_state["analyzed_images"] = outfit_images.copy()

            st.session_state[
                "analysis_result"
            ] = evaluate_outfit(outfit)

        saved_outfit = st.session_state.get(
            "analyzed_outfit"
        )

        if saved_outfit == outfit:

            result = st.session_state.get(
                "analysis_result"
            )

            if result:

                st.header("Harmony analysis.")

                ratios = area_controls(outfit, "analysis_area_")
                result = evaluate_outfit(outfit, ratios)
                show_composition(result["composition"])

                styling_insight(result["composition"])
                with st.expander("색상 역할 직접 지정 (스타일링 메모)"):
                    st.caption("수동 역할은 스타일링 메모이며 자동 평가 점수에는 반영하지 않습니다.")
                    for row in result["composition"]["roles"].itertuples(index=False):
                        st.selectbox(next(k for k,v in CATEGORY_KEYS.items() if v==row.category), list(ROLE_NAMES.values()), index=list(ROLE_NAMES).index(row.role), key="role_note_"+row.category)

                st.subheader(
                    "의류 조합별 조화도"
                )

                pair_df = pd.DataFrame(
                    result["pair_results"]
                )

                pair_df["조합"] = (
                    pair_df["item1"]
                    + " + "
                    + pair_df["item2"]
                )

                show_pair_chart(pair_df, outfit)

                display_df = pair_df[
                    ["조합", "score"]
                ].rename(
                    columns={
                        "score": "조화도 점수"
                    }
                )

                with st.expander("색상 쌍 상세 수치"):
                    st.dataframe(
                        display_df,
                        hide_index=True,
                        use_container_width=True
                    )

    else:

        st.info(
            "의류 사진을 두 종류 이상 "
            "등록해 주세요."
        )


# ==========================================
# 8. 기능 2 - AI 코디 추천
# ==========================================

elif menu == "02. AI 코디 추천":

    st.markdown(
        '<div class="section-label">'
        '02 / STYLE'
        '</div>',
        unsafe_allow_html=True
    )

    st.header("Build your wardrobe.")

    st.write(
        "가지고 있는 옷을 여러 벌 등록하면 "
        "AI가 가능한 색상 조합을 비교합니다. ADD ITEM에 여러 사진을 드래그하거나 클릭하세요."
    )

    wardrobe = {}

    image_library = {}

    for category in CATEGORIES:

        if category == ESSENTIALS[0]:
            st.markdown('<div class="section-label">01 / ESSENTIALS</div>', unsafe_allow_html=True)
        if category == next(iter(ACCESSORIES)):
            st.markdown('<div class="section-label">02 / THE DETAILS — OPTIONAL</div>', unsafe_allow_html=True)
        with st.expander(
            f"{ENGLISH[category]} / {category}",
            expanded=(category in ["상의", "하의"])
        ):

            uploaded_files = st.file_uploader(
                f"{category} 사진 등록",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key=f"wardrobe_{category}",
                label_visibility="collapsed"
            )

            wardrobe[category] = []

            if uploaded_files:

                for start in range(
                    0, len(uploaded_files), 4
                ):

                    columns = st.columns(4)

                    batch = uploaded_files[
                        start:start + 4
                    ]

                    for offset, uploaded in enumerate(
                        batch
                    ):

                        index = start + offset

                        with columns[offset]:

                            item_id = (
                                f"{category}_{index}"
                            )

                            rgb = process_upload(
                                uploaded,
                                f"wardrobe_color_{item_id}"
                            )

                            name = st.text_input(
                                "의류 이름",
                                value=f"{ENGLISH[category]} {index+1:02d}",
                                key=f"name_{item_id}"
                            )

                            wardrobe[category].append({
                                "id": item_id,
                                "name": name,
                                "rgb": rgb
                            })

                            image_library[item_id] = (
                                uploaded.getvalue()
                            )

    st.divider()

    registered_count = sum(
        len(items)
        for items in wardrobe.values()
    )

    st.metric(
        "등록된 의류",
        f"{registered_count}개"
    )

    top_k = st.slider(
        "추천 코디 개수",
        min_value=1,
        max_value=10,
        value=5
    )

    active_categories = [
        category
        for category, items in wardrobe.items()
        if items
    ]

    if len(active_categories) >= 2:

        if st.button(
            "FIND MY BEST OUTFITS",
            key="recommend_button"
        ):

            try:

                with st.spinner(
                    "AI가 최적의 코디를 찾고 있습니다..."
                ):

                    result = recommend_outfits(
                        wardrobe,
                        top_k=top_k
                    )

                st.session_state[
                    "recommend_result"
                ] = result

                st.session_state[
                    "recommend_input"
                ] = (
                    wardrobe,
                    top_k,
                    image_library
                )

            except ValueError as error:

                st.error(str(error))

                st.session_state.pop(
                    "recommend_result", None
                )

        saved_input = st.session_state.get(
            "recommend_input"
        )

        if saved_input == (
            wardrobe,
            top_k,
            image_library
        ):

            result = st.session_state.get(
                "recommend_result"
            )

            if result:

                st.header("Your best outfits.")

                st.metric(
                    "분석한 전체 조합",
                    f"{result['total_combinations']:,}가지"
                )

                for rank, recommendation in enumerate(
                    result["recommendations"], 1
                ):

                    selected = recommendation["outfit"]
                    st.markdown(f'<div class="look-heading"><strong>LOOK {rank:02d}</strong><span>{recommendation["score"]:.2f} / 100</span></div>', unsafe_allow_html=True)
                    palette = {category:item["rgb"] for category,item in selected.items()}
                    photos = {category:image_library[item["id"]] for category,item in selected.items()}
                    with st.spinner("룩북 이미지 준비 중..."):
                        with st.expander("이미지 분리 방식", expanded=False):
                            modes = {}
                            options = {"auto":"일반 배경 제거", "original":"원본 사진 유지", "color":"색상 기반 분리 / 표준", "color_narrow":"색상 기반 분리 / 좁게", "color_wide":"색상 기반 분리 / 넓게"}
                            for label in palette:
                                modes[label] = st.selectbox(label, list(options), format_func=options.get, key=f"look_mode_{rank}_{label}")
                        mask_editor(photos, palette, modes, f"look_{rank}")
                        cutouts = lookbook(photos, palette, modes=modes)
                    show_palette(palette)
                    if st.button("EDIT IN COLOR STUDIO", key=f"edit_look_{rank}"):
                        st.session_state["analyzed_outfit"] = palette.copy()
                        st.session_state["analyzed_images"] = photos.copy()
                        st.session_state["analysis_result"] = evaluate_outfit(palette)
                        st.session_state["studio_signature"] = None
                        for garment, chosen_mode in modes.items():
                            st.session_state["preview_mode_"+garment] = chosen_mode
                        st.session_state["chroma_page"] = NAV_ITEMS[2][0]
                        st.rerun()
                    st.download_button("SAVE LOOKBOOK / PNG", data=export_lookbook(cutouts, palette, rank, recommendation["score"]), file_name=f"CHROMA_LOOK_{rank:02d}.png", mime="image/png", key=f"save_look_{rank}")

    else:

        st.info(
            "최소 두 종류 이상의 의류를 "
            "등록해 주세요."
        )


# ==========================================
# 9. 기능 3 - 컬러 시뮬레이션
# ==========================================

elif menu == "03. 컬러 시뮬레이션":

    st.markdown(
        '<div class="section-label">'
        '03 / SIMULATE'
        '</div>',
        unsafe_allow_html=True
    )

    st.header("Change the accent.")

    st.write(
        "특정 의류의 색상을 바꾸면 "
        "전체 코디의 조화도가 어떻게 달라질까요?"
    )

    use_previous = False

    previous = st.session_state.get(
        "analyzed_outfit"
    )

    if previous:

        use_previous = st.checkbox(
            "조화도 분석에서 등록한 코디 사용",
            value=True
        )

    outfit = {}
    outfit_images = {}

    if use_previous:

        outfit = previous.copy()
        outfit_images = st.session_state.get("analyzed_images", {}).copy()

    else:

        outfit, outfit_images = upload_outfit("simulate")

    if len(outfit) >= 2:

        ratios = area_controls(outfit, "simulation_area_")
        st.subheader("Original palette")
        show_palette(outfit, ratios)

        # Keep edits independent of temporary Streamlit widget state.
        signature = hashlib.sha256(repr((use_previous, [(k, tuple(v), hashlib.sha256(outfit_images.get(k, b" ")).hexdigest()) for k,v in outfit.items()])).encode()).hexdigest()[:20]
        if st.session_state.get("studio_signature") != signature:
            st.session_state["studio_signature"] = signature
            st.session_state["studio_colors"] = {k: tuple(v) for k,v in outfit.items()}
            st.session_state["studio_previous"] = {k: tuple(v) for k,v in outfit.items()}
            st.session_state["studio_revision"] = st.session_state.get("studio_revision", 0) + 1
        edits = st.session_state["studio_colors"]
        category = st.selectbox("색상을 변경할 의류", list(outfit.keys()), key="studio_category_"+signature)
        reset_one, reset_all = st.columns(2)
        if reset_one.button("선택 의류 색상 초기화", key="studio_reset_one"):
            edits[category] = tuple(outfit[category])
            st.session_state["studio_revision"] += 1
        if reset_all.button("전체 색상 초기화", key="studio_reset_all"):
            edits.update({k: tuple(v) for k,v in outfit.items()})
            st.session_state["studio_revision"] += 1
        new_color = st.color_picker(
            "변경할 색상", value=rgb_to_hex(edits[category]),
            key=f"studio_picker_{signature}_{category}_{st.session_state['studio_revision']}"
        )
        edits[category] = tuple(hex_to_rgb(new_color))
        modified = dict(edits)
        previous_colors = st.session_state["studio_previous"].copy()
        changed = [k for k in outfit if tuple(outfit[k]) != modified[k]]
        st.caption("변경한 색상은 다른 의류를 선택해도 유지됩니다. · 변경 의류: " + (", ".join(changed) if changed else "없음"))
        chips = ''.join(f'<span class="chroma-edit-chip"><i style="background:{rgb_to_hex(modified[k])}"></i>{escape(ENGLISH[k])} · {rgb_to_hex(modified[k])}</span>' for k in modified)
        st.markdown('<div class="chroma-edit-summary">'+chips+'</div>', unsafe_allow_html=True)

        preview = st.checkbox("의류 이미지 색상 미리보기", value=True, key="visual_simulation")
        modes = {}
        if preview:
            st.caption("색상 변경은 자동으로 적용됩니다. 원본 사진 모드에서는 유사한 색의 배경도 변할 수 있습니다.")
            with st.expander("이미지 분리 방식 조절", expanded=True):
                options = {"auto":"일반 배경 제거", "original":"원본 사진 유지", "color":"색상 기반 분리 / 표준", "color_narrow":"색상 기반 분리 / 좁게", "color_wide":"색상 기반 분리 / 넓게"}
                for label in outfit:
                    if label not in outfit_images:
                        continue
                    modes[label] = st.selectbox(label, list(options), format_func=options.get,
                        key="preview_mode_"+label)
                st.caption("단독 상품은 일반 배경 제거, 착용 사진은 색상 기반 분리를 시도하세요. 주변이 함께 남으면 좁게, 일부가 사라지면 넓게 또는 Restore로 보정하세요.")
        if preview:
            mask_editor(outfit_images, outfit, modes, "simulation")
        before_score = evaluate_outfit(outfit, ratios)["total_score"]
        after_score = evaluate_outfit(modified, ratios)["total_score"]
        result = {"original_outfit": outfit, "modified_outfit": modified,
                  "before_score": before_score, "after_score": after_score,
                  "difference": after_score - before_score}

        st.divider()

        before, after = st.columns(2)

        with before:

            st.subheader("BEFORE")
            if preview and outfit_images:
                lookbook(outfit_images, outfit, animate=False, modes=modes)

            show_score(
                result["before_score"]
            )

            show_palette(
                result["original_outfit"], ratios
            )

        with after:

            st.subheader("AFTER")
            if preview and outfit_images:
                targets = {k: modified[k] for k in outfit if k in changed or tuple(previous_colors[k]) != modified[k]}
                lookbook(outfit_images, outfit, animate=False, modes=modes, targets=targets, previous_targets=previous_colors)
                st.session_state["studio_previous"] = modified.copy()

            show_score(
                result["after_score"]
            )

            show_palette(
                result["modified_outfit"], ratios
            )

        st.metric(
            "조화도 변화",
            f"{result['after_score']:.2f}점",
            delta=(
                f"{result['difference']:+.2f}점"
            )
        )

        st.divider()


        summary = pd.DataFrame([
            {"category": k, "before_hex": rgb_to_hex(outfit[k]), "after_hex": rgb_to_hex(modified[k]),
             "before_harmony": result["before_score"], "after_harmony": result["after_score"]}
            for k in outfit
        ])
        st.download_button("SAVE COLOR EDIT / CSV", summary.to_csv(index=False).encode("utf-8-sig"),
                           file_name="CHROMA_COLOR_EDIT.csv", mime="text/csv", key="save_color_edit")

        st.subheader(
            "AI 추천 포인트 컬러"
        )
        st.caption("현재 변경된 코디를 기준으로 선택 의류의 후보 색상을 비교합니다.")

        preset_colors = {
            "블랙": hex_to_rgb("#202020"),
            "화이트": hex_to_rgb("#F5F5F5"),
            "버건디": hex_to_rgb("#702D42"),
            "레드": hex_to_rgb("#AA263B"),
            "네이비": hex_to_rgb("#283B59"),
            "올리브": hex_to_rgb("#647A56"),
            "베이지": hex_to_rgb("#D5C4A1"),
            "브라운": hex_to_rgb("#332C28")
        }

        if st.button(
            "COMPARE ACCENT COLORS",
            key="compare_button"
        ):

            results = compare_colors(
                modified,
                category,
                preset_colors, ratios
            )

            st.session_state[
                "accent_results"
            ] = results

            st.session_state[
                "accent_input"
            ] = (modified.copy(), category, ratios)

        if st.session_state.get(
            "accent_input"
        ) == (modified, category, ratios):

            results = st.session_state.get(
                "accent_results", []
            )

            for rank, item in enumerate(
                results, 1
            ):

                c1, c2, c3, c4, c5 = st.columns(
                    [1, 3, 2, 2, 2]
                )

                with c1:

                    color = rgb_to_hex(
                        item["rgb"]
                    )

                    st.markdown(
                        f"""
                        <div style="
                            background:{color};
                            height:42px;
                            border:1px solid #CCCCCC;
                        "></div>
                        """,
                        unsafe_allow_html=True
                    )

                with c2:

                    st.write(
                        f"{rank}. "
                        f"{item['color_name']}"
                    )

                with c3:

                    st.write(
                        f"{item['score']:.2f}점"
                    )

                with c4:

                    st.write(
                        f"{item['difference']:+.2f}점"
                    )

                def apply_suggested_color(label=category, rgb=tuple(item["rgb"])):
                    st.session_state["studio_colors"][label] = rgb
                    st.session_state["studio_revision"] += 1

                with c5:
                    st.button("APPLY", key=f"apply_suggestion_{rank}", on_click=apply_suggested_color)


    else:

        st.info(
            "최소 두 종류의 의류를 등록하거나 "
            "이전에 분석한 코디를 사용해 주세요."
        )


# ==========================================
# 10. 기능 4 - 프로젝트 정보
# ==========================================

elif menu == "04. 프로젝트 정보":

    st.markdown(
        '<div class="section-label">'
        '04 / ABOUT'
        '</div>',
        unsafe_allow_html=True
    )

    st.header("Behind the intelligence.")

    st.write(
        "CHROMA는 의류 이미지에서 색상 정보를 "
        "추출하고 머신러닝을 통해 색상 조화도를 "
        "예측하는 AI 스타일링 프로그램입니다."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "원본 의류 이미지",
        "44,096"
    )

    c2.metric(
        "전처리 이미지",
        "12,701"
    )

    c3.metric(
        "학습용 색상 쌍",
        "38,116"
    )

    st.divider()

    st.subheader("Machine learning performance")
    st.caption(f"회귀 모델: {model_data['model_name']} · DeepFashion-Multimodal")
    st.caption("아래 지표는 계산식 기반 목표값을 예측한 기존 회귀 모델의 성능이며, 최종 강조색 평가의 정확도가 아닙니다.")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test R²",
        f"{model_data['test_r2']:.4f}"
    )

    c2.metric(
        "MAE (100점 기준)",
        f"{model_data['score_mae']:.3f}"
    )

    c3.metric(
        "RMSE (100점 기준)",
        f"{model_data['score_rmse']:.3f}"
    )

    comparison_file = (
        ROOT
        / "models"
        / "model_comparison.csv"
    )

    comparison = pd.read_csv(
        comparison_file
    )

    st.dataframe(
        comparison.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.bar_chart(
        comparison.set_index(
            "model"
        )[["R2"]]
    )

    st.subheader("Actual vs. Predicted")

    predictions = pd.read_csv(
        ROOT
        / "models"
        / "test_predictions.csv"
    )

    st.scatter_chart(
        predictions,
        x="actual_score",
        y="predicted_score"
    )

    st.divider()

    st.subheader("Dataset")

    st.markdown(
        "[DeepFashion-Multimodal]"
        "(https://github.com/yumingj/"
        "DeepFashion-MultiModal)"
    )

    st.subheader("Limitations")
    st.caption("액세서리 면적비는 데이터셋에서 추출하지 않은 실험적 기본값입니다. 금속의 광택과 소재는 평가하지 않습니다.")

    st.write(
        "본 모델은 색채 조화도 계산식에서 "
        "생성한 목표값을 학습한 회귀 모델입니다. "
        "실제 사용자의 패션 선호도를 "
        "직접 학습한 것은 아닙니다."
    )

    st.write(
        "대표 색상 추출 결과는 조명, 배경, "
        "의류의 무늬에 영향을 받을 수 있습니다. "
        "기존 조화도는 색상 쌍 예측값의 평균이며, 최종 점수는 "
        "추정 면적비와 실험적 강조색 규칙을 추가 반영합니다. "
        "이 규칙은 사람의 선호도에 대해 검증되지 않았습니다."
    )

    st.write(
        "의류의 형태, 소재, 계절, 체형 및 "
        "개인 취향은 현재 분석 대상에 "
        "포함되지 않습니다."
    )


# ==========================================
# 11. 하단 푸터
# ==========================================

st.divider()

st.markdown(
    """
    <div style="
        font-size:11px;
        color:#888888;
        letter-spacing:2px;
        text-align:center;
        padding:20px;
    ">
        CHROMA. © 2026
        &nbsp; / &nbsp;
        AI PERSONAL STYLIST
        &nbsp; / &nbsp;
        MACHINE LEARNING PROJECT
    </div>
    """,
    unsafe_allow_html=True
)