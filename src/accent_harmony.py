
from itertools import combinations

import numpy as np
import pandas as pd

from color_roles import (
    estimate_area_ratios,
    classify_color_roles
)


# ==========================================
# 1. 기본 조화도
# ==========================================

def basic_harmony(pair_scores):

    return float(
        np.mean(list(pair_scores.values()))
    )


# ==========================================
# 2. 면적비 가중 조화도
# ==========================================

def weighted_harmony(pair_scores, area_ratios):

    numerator = 0.0
    denominator = 0.0

    for (category1, category2), score in (
        pair_scores.items()
    ):

        weight = (
            area_ratios[category1]
            * area_ratios[category2]
        )

        numerator += score * weight
        denominator += weight

    if denominator == 0:
        return basic_harmony(pair_scores)

    return numerator / denominator


# ==========================================
# 3. 강조색의 시각적 역할 평가
# ==========================================

def soft_accent_weight(area):

    # 강조색의 기본 반영 비중
    base_weight = min(0.30, area * 2)

    # 15%부터 20%까지 부드럽게 감소
    t = np.clip(
        (area - 0.15) / 0.05,
        0,
        1
    )

    smooth = t ** 2 * (3 - 2 * t)

    return float(
        base_weight * (1 - smooth)
    )


def cohesion_gate(cohesion):

    if cohesion is None:
        return 0.5

    return float(
        np.clip(cohesion / 100, 0, 1) ** 2
    )



def evaluate_accent(
    accent,
    role_df,
    pair_scores
):

    category = accent["category"]

    area = accent["area_ratio"]
    chroma = accent["chroma"]
    contrast = accent["contrast"]

    base = role_df[
        role_df["role"] != "accent"
    ]

    base_categories = set(base["category"])

    # --------------------------------------
    # A. 면적 균형
    # --------------------------------------

    area_score = 100 * np.exp(
        -0.5 * ((area - 0.10) / 0.10) ** 2
    )

    # --------------------------------------
    # B. 시각적 대비
    # --------------------------------------

    contrast_score = 100 * np.clip(
        (contrast - 20) / 50,
        0,
        1
    )

    # --------------------------------------
    # C. 기본 배색 통일성
    # --------------------------------------

    base_scores = {
        pair: score
        for pair, score in pair_scores.items()
        if all(
            item in base_categories
            for item in pair
        )
    }

    base_areas = dict(zip(
        base["category"],
        base["area_ratio"]
    ))

    if base_scores:

        cohesion_score = weighted_harmony(
            base_scores,
            base_areas
        )

    else:

        # 기본 색상이 하나뿐인 경우
        # 색상 쌍 통일성 평가가 불가능함

        cohesion_score = None

    # --------------------------------------
    # D. 크로마 대비
    # --------------------------------------

    base_chroma = np.average(
        base["chroma"],
        weights=base["area_ratio"]
    )

    chroma_difference = max(
        0,
        chroma - base_chroma
    )

    chroma_score = 100 * np.clip(
        chroma_difference / 50,
        0,
        1
    )

    # --------------------------------------
    # E. 강조색 효과 종합
    # --------------------------------------

    components = {
        "area_balance": (area_score, 0.30),
        "visual_contrast": (contrast_score, 0.25),
        "base_cohesion": (cohesion_score, 0.30),
        "chroma_contrast": (chroma_score, 0.15)
    }

    valid = [
        (score, weight)
        for score, weight in components.values()
        if score is not None
    ]

    accent_score = (
        sum(score * weight for score, weight in valid)
        / sum(weight for score, weight in valid)
    )

    return {
        "category": category,
        "color": accent["color"],
        "area_ratio": area,
        "area_balance": float(area_score),
        "visual_contrast": float(contrast_score),
        "base_cohesion": cohesion_score,
        "chroma_contrast": float(chroma_score),
        "accent_score": float(accent_score)
    }


# ==========================================
# 4. 전체 조화도 분석
# ==========================================

def analyze_accent_harmony(
    outfit,
    pair_scores,
    area_ratios=None
):

    if len(outfit) < 2:
        raise ValueError(
            "최소 두 종류의 의류가 필요합니다."
        )

    expected_pairs = {
        frozenset(pair)
        for pair in combinations(outfit, 2)
    }

    actual_pairs = {
        frozenset(pair)
        for pair in pair_scores
    }

    if (
        actual_pairs != expected_pairs
        or len(pair_scores) != len(expected_pairs)
    ):
        raise ValueError("색상 쌍 데이터가 올바르지 않습니다.")

    if any(
        not np.isfinite(score)
        or not 0 <= score <= 100
        for score in pair_scores.values()
    ):
        raise ValueError("조화도는 0~100점이어야 합니다.")

    if area_ratios is None:

        area_ratios, method, sample_count = (
            estimate_area_ratios(outfit.keys())
        )

    else:

        method = "사용자 직접 설정"
        sample_count = 0

    if set(area_ratios) != set(outfit):
        raise ValueError("의류와 면적비 항목이 일치해야 합니다.")

    if any(
        not np.isfinite(value) or value <= 0
        for value in area_ratios.values()
    ):
        raise ValueError("면적비는 양수여야 합니다.")

    total = sum(area_ratios.values())

    area_ratios = {
        category: value / total
        for category, value in area_ratios.items()
    }

    role_df = classify_color_roles(
        outfit,
        area_ratios
    )

    basic = basic_harmony(pair_scores)

    weighted = weighted_harmony(
        pair_scores,
        area_ratios
    )

    accents = role_df[
        role_df["role"] == "accent"
    ]

    accent_results = []

    for _, accent in accents.iterrows():

        result = evaluate_accent(
            accent,
            role_df,
            pair_scores
        )

        accent_results.append(result)

    # 강조색이 없는 경우

    if not accent_results:

        accent_effect = None
        final_score = weighted
        accent_weight = 0.0

    else:

        accent_effect = float(np.average(
            [
                result["accent_score"]
                for result in accent_results
            ],
            weights=[
                result["area_ratio"]
                for result in accent_results
            ]
        ))

       
        # 강조색별 면적 기반 가중치

        weights = [
            soft_accent_weight(
                item["area_ratio"]
            )
            for item in accent_results
        ]

        # 전체 강조색 반영 비중 제한

        total_weight = sum(weights)

        scale = (
            min(1.0, 0.30 / total_weight)
            if total_weight > 0
            else 0.0
        )

        adjustment = 0.0
        accent_weight = 0.0

        for item, weight in zip(
            accent_results,
            weights
        ):

            weight *= scale

            difference = (
                item["accent_score"] - weighted
            )

            # 기본 배색의 조화도가 낮으면
            # 강조색에 의한 점수 상승을 제한

            if difference > 0:

                gate = cohesion_gate(
                    item["base_cohesion"]
                )

                weight *= gate

            adjustment += difference * weight
            accent_weight += weight

        final_score = float(
            np.clip(
                weighted + adjustment,
                0,
                100
            )
        )


    return {
        "basic_score": basic,
        "weighted_score": weighted,
        "accent_effect": accent_effect,
        "accent_weight": accent_weight,
        "final_score": float(final_score),
        "area_ratios": area_ratios,
        "area_method": method,
        "sample_count": sample_count,
        "roles": role_df,
        "accents": accent_results
    }


# ==========================================
# 5. 테스트
# ==========================================

if __name__ == "__main__":

    outfit = {
        "top": "#C7C6C2",
        "bottom": "#141415",
        "bag": "#A5313D"
    }

    # 기존 CHROMA 웹사이트의 실제 예측 결과

    pair_scores = {
        ("top", "bottom"): 64.78,
        ("top", "bag"): 40.93,
        ("bottom", "bag"): 30.61
    }

    result = analyze_accent_harmony(
        outfit,
        pair_scores
    )

    print("=" * 50)
    print("CHROMA. - Accent Harmony Analysis")
    print("=" * 50)

    print("\n[평가 방식 비교]")

    print(
        "기존 조화도:",
        round(result["basic_score"], 2)
    )

    print(
        "면적비 반영 조화도:",
        round(result["weighted_score"], 2)
    )

    if result["accent_effect"] is not None:

        print(
            "강조색 효과:",
            round(result["accent_effect"], 2)
        )

    print(
        "강조색 반영 비중:",
        round(result["accent_weight"] * 100, 2),
        "%"
    )

    print(
        "최종 조화도:",
        round(result["final_score"], 2)
    )

    print("\n[강조색 상세 평가]")

    for accent in result["accents"]:

        print("\n색상:", accent["color"])

        print(
            "면적 균형:",
            round(accent["area_balance"], 2)
        )

        print(
            "시각적 대비:",
            round(accent["visual_contrast"], 2)
        )

        cohesion = accent["base_cohesion"]

        print(
            "기본 배색 통일성:",
            round(cohesion, 2)
            if cohesion is not None
            else "평가 불가"
        )

        print(
            "크로마 대비:",
            round(accent["chroma_contrast"], 2)
        )

        print(
            "강조색 종합 점수:",
            round(accent["accent_score"], 2)
        )

    print("\n[색상 역할 분석]")

    print(
        result["roles"].round(3).to_string(
            index=False
        )
    )

    print("\n강조색 고려 조화도 분석 완료!")
