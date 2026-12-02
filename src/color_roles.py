
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.color import rgb2lab


ROOT = Path(__file__).resolve().parent.parent

AREA_CSV = ROOT / "dataset" / "clothing_area_ratios.csv"

CATEGORIES = [
    "top",
    "bottom",
    "outer",
    "shoes",
    "bag"
]

CATEGORY_NAMES = {
    "top": "상의",
    "bottom": "하의",
    "outer": "아우터",
    "shoes": "신발",
    "bag": "가방"
}

area_df = pd.read_csv(AREA_CSV)


# ==========================================
# 1. HEX 색상을 CIELAB으로 변환
# ==========================================

def hex_to_lab(hex_color):

    hex_color = hex_color.lstrip("#")

    rgb = np.array([
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16)
    ], dtype=float) / 255.0

    lab = rgb2lab(
        rgb.reshape(1, 1, 3)
    )[0, 0]

    return lab


# ==========================================
# 2. 의류 조합별 면적비 추정
# ==========================================

def estimate_area_ratios(categories):

    categories = list(categories)

    if not categories:
        raise ValueError("의류가 없습니다.")

    # 정확히 일치하는 의류 조합 검색

    exact = area_df.copy()

    for category in CATEGORIES:

        expected = int(category in categories)

        exact = exact[
            exact[f"{category}_present"] == expected
        ]

    # 표본이 충분하면 정확히 일치하는 조합 사용

    if len(exact) >= 30:

        selected = exact

        method = "정확히 일치하는 의류 조합"

    else:

        # 필요한 의류를 모두 포함하는 이미지 검색

        selected = area_df.copy()

        for category in categories:

            selected = selected[
                selected[f"{category}_present"] == 1
            ]

        method = "포함 관계 기반 면적비 재계산"

    sample_count = len(selected)

    # 해당 조합이 존재하지 않는 경우

    if sample_count == 0:

        values = {}

        for category in categories:

            present = area_df[
                (area_df[f"{category}_present"] == 1)
                & (area_df["clothing_count"] >= 2)
            ]

            value = present[
                f"{category}_ratio"
            ].median()

            values[category] = float(value)

        total = sum(values.values())

        ratios = {
            category: value / total
            for category, value in values.items()
        }

        return ratios, "의류별 중앙값 기반 추정", 0

    # 선택된 의류의 픽셀 수만 사용

    columns = [
        f"{category}_pixels"
        for category in categories
    ]

    pixels = selected[columns].to_numpy(
        dtype=float
    )

    totals = pixels.sum(
        axis=1,
        keepdims=True
    )

    normalized = pixels / totals

    means = normalized.mean(axis=0)

    ratios = {
        category: float(value)
        for category, value in zip(
            categories,
            means
        )
    }

    return ratios, method, sample_count


# ==========================================
# 3. 색상 크로마 계산
# ==========================================

def calculate_chroma(lab):

    return float(
        np.sqrt(lab[1] ** 2 + lab[2] ** 2)
    )


# ==========================================
# 4. 색차 계산 (Delta E 1976)
# ==========================================

def calculate_color_difference(lab1, lab2):

    return float(
        np.linalg.norm(lab1 - lab2)
    )


# ==========================================
# 5. 주조색 / 보조색 / 강조색 판별
# ==========================================

def classify_color_roles(outfit, area_ratios):

    labs = {
        category: hex_to_lab(color)
        for category, color in outfit.items()
    }

    dominant = max(
        area_ratios,
        key=area_ratios.get
    )

    results = []

    for category, color in outfit.items():

        lab = labs[category]

        area = area_ratios[category]

        chroma = calculate_chroma(lab)

        others = [
            other
            for other in outfit
            if other != category
        ]

        other_area = sum(
            area_ratios[other]
            for other in others
        )

        if other_area > 0:

            contrast = sum(
                calculate_color_difference(
                    lab,
                    labs[other]
                ) * area_ratios[other]
                for other in others
            ) / other_area

        else:

            contrast = 0.0

        # 색상 역할 판별

        if category == dominant:

            role = "dominant"

        elif (
            area <= 0.20
            and chroma >= 25
            and contrast >= 30
        ):

            role = "accent"

        else:

            role = "secondary"

        results.append({
            "category": category,
            "color": color,
            "area_ratio": area,
            "chroma": chroma,
            "contrast": contrast,
            "role": role
        })

    return pd.DataFrame(results)


# ==========================================
# 6. 테스트
# ==========================================

if __name__ == "__main__":

    outfit = {
        "top": "#C7C6C2",
        "bottom": "#141415",
        "bag": "#A5313D"
    }

    ratios, method, sample_count = (
        estimate_area_ratios(outfit.keys())
    )

    result = classify_color_roles(
        outfit,
        ratios
    )

    print("=" * 50)
    print("CHROMA. - Color Role Analysis")
    print("=" * 50)

    print("\n면적비 추정 방식:", method)
    print("활용 데이터 개수:", sample_count)

    role_names = {
        "dominant": "주조색",
        "secondary": "보조색",
        "accent": "강조색"
    }

    for row in result.itertuples(index=False):

        print("\n" + "-" * 40)

        print("의류:", CATEGORY_NAMES[row.category])
        print("색상:", row.color)

        print(
            f"추정 면적비: "
            f"{row.area_ratio * 100:.2f}%"
        )

        print(f"크로마: {row.chroma:.2f}")
        print(f"평균 색차: {row.contrast:.2f}")

        print("색상의 역할:", role_names[row.role])

    print("\n면적비 합계:", round(
        sum(ratios.values()) * 100, 4
    ))

    print("\n색상 역할 분석 완료!")
