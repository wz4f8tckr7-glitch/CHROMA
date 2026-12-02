
from pathlib import Path
from itertools import combinations

import pandas as pd

from predict_harmony import (
    predict_pair,
    hex_to_rgb
)

from accent_harmony import (
    analyze_accent_harmony
)


ROOT = Path(__file__).resolve().parent.parent

OUTPUT_CSV = (
    ROOT / "models" / "accent_comparison.csv"
)


# ==========================================
# 1. 테스트 코디 설정
# ==========================================

TEST_OUTFITS = {

    "01. 무채색 + 레드 포인트": {
        "top": "#C7C6C2",
        "bottom": "#141415",
        "bag": "#A5313D"
    },

    "02. 무채색 코디": {
        "top": "#EEEEEE",
        "bottom": "#141415",
        "bag": "#777777"
    },

    "03. 톤온톤 코디": {
        "top": "#E8DCC5",
        "bottom": "#B49A78",
        "bag": "#72543A"
    },

    "04. 다중 고채도 코디": {
        "top": "#FF2424",
        "bottom": "#22C540",
        "bag": "#1745FF"
    },

    "05. 네이비 + 옐로우 포인트": {
        "top": "#23395B",
        "bottom": "#D8D2C4",
        "bag": "#F2C230"
    },

    "06. 레드 상의 + 무채색": {
        "top": "#A5313D",
        "bottom": "#141415",
        "bag": "#C7C6C2"
    },

    "07. 올블랙 코디": {
        "top": "#141415",
        "bottom": "#141415",
        "bag": "#141415"
    },

    "08. 다섯 가지 의류 코디": {
        "top": "#E8E3D8",
        "bottom": "#343B45",
        "outer": "#74634F",
        "shoes": "#F5F5F5",
        "bag": "#8E293B"
    }
}


CATEGORY_NAMES = {
    "top": "상의",
    "bottom": "하의",
    "outer": "아우터",
    "shoes": "신발",
    "bag": "가방"
}


# ==========================================
# 2. 기존 머신러닝 모델 연결
# ==========================================

def get_pair_scores(outfit):

    pair_scores = {}

    for category1, category2 in combinations(
        outfit.keys(), 2
    ):

        rgb1 = hex_to_rgb(
            outfit[category1]
        )

        rgb2 = hex_to_rgb(
            outfit[category2]
        )

        score = predict_pair(
            rgb1,
            rgb2
        )

        pair_scores[
            (category1, category2)
        ] = float(score)

    return pair_scores


# ==========================================
# 3. 평가 방식 비교 실험
# ==========================================

print("=" * 60)
print("CHROMA. - Accent Harmony Comparison")
print("=" * 60)

results = []

for name, outfit in TEST_OUTFITS.items():

    pair_scores = get_pair_scores(outfit)

    result = analyze_accent_harmony(
        outfit,
        pair_scores
    )

    basic = result["basic_score"]
    weighted = result["weighted_score"]
    final = result["final_score"]

    difference = final - basic

    accent_names = [
        CATEGORY_NAMES[item["category"]]
        for item in result["accents"]
    ]

    accent_text = (
        ", ".join(accent_names)
        if accent_names
        else "없음"
    )

    print("\n" + "-" * 60)
    print(name)

    print(f"기존 조화도: {basic:.2f}")
    print(f"면적비 반영: {weighted:.2f}")
    print(f"강조색 고려: {final:.2f}")
    print(f"점수 변화: {difference:+.2f}")
    print(f"강조색: {accent_text}")

    print("\n[색상 역할]")

    print(
        result["roles"][
            [
                "category",
                "color",
                "area_ratio",
                "role"
            ]
        ].round(3).to_string(index=False)
    )

    results.append({
        "outfit": name,
        "basic_score": basic,
        "weighted_score": weighted,
        "accent_score": final,
        "difference": difference,
        "accent_effect": result["accent_effect"],
        "accent_weight": result["accent_weight"],
        "accent_categories": accent_text
    })


# ==========================================
# 4. 전체 비교 결과 저장
# ==========================================

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("최종 비교 결과")
print("=" * 60)

print(
    df[
        [
            "outfit",
            "basic_score",
            "weighted_score",
            "accent_score",
            "difference"
        ]
    ].round(2).to_string(index=False)
)

print("\n저장 위치:", OUTPUT_CSV)


# ==========================================
# 5. 강조색 면적비 민감도 분석
# ==========================================

print("\n" + "=" * 60)
print("강조색 면적비 민감도 분석")
print("=" * 60)

outfit = TEST_OUTFITS[
    "01. 무채색 + 레드 포인트"
]

pair_scores = get_pair_scores(outfit)

for bag_percent in [
    1, 5, 10, 15, 19, 20, 20.1, 21, 25, 30, 40
]:

    bag_ratio = bag_percent / 100

    remaining = 1 - bag_ratio

    ratios = {
        "top": remaining * 40.29 / 84.12,
        "bottom": remaining * 43.83 / 84.12,
        "bag": bag_ratio
    }

    result = analyze_accent_harmony(
        outfit,
        pair_scores,
        area_ratios=ratios
    )

    print(
        f"가방 면적 {bag_percent:5.1f}% | "
        f"면적비 반영 {result['weighted_score']:.2f} | "
        f"최종 {result['final_score']:.2f} | "
        f"강조색 {'있음' if result['accents'] else '없음'}"
    )

print("\n모든 비교 실험이 완료되었습니다!")
