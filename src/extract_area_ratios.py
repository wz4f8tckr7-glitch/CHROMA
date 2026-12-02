
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


# ==========================================
# 1. 경로 설정
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

PARSING_DIR = ROOT / "dataset" / "parsing"

COLOR_CSV = ROOT / "dataset" / "clothing_colors.csv"

OUTPUT_CSV = ROOT / "dataset" / "clothing_area_ratios.csv"

SUMMARY_CSV = ROOT / "dataset" / "area_ratio_summary.csv"


# ==========================================
# 2. 의류 종류별 마스크 ID
# ==========================================

CATEGORIES = {
    "top": [1],
    "bottom": [3, 5],
    "outer": [2],
    "shoes": [11],
    "bag": [12]
}

MIN_PIXELS = 100


# ==========================================
# 3. 기존 데이터 불러오기
# ==========================================

color_df = pd.read_csv(COLOR_CSV)

mask_files = sorted(PARSING_DIR.rglob("*.png"))

mask_lookup = {
    path.stem.removesuffix("_segm"): path
    for path in mask_files
}

results = []
failed = 0

print("=" * 50)
print("CHROMA. - Clothing Area Analysis")
print("=" * 50)

print("마스크 이미지:", len(mask_files))
print("기존 색상 데이터:", len(color_df))


# ==========================================
# 4. 의류별 픽셀 면적 계산
# ==========================================

for index, row in enumerate(
    color_df.itertuples(index=False), 1
):

    filename = row.filename
    image_stem = Path(filename).stem

    mask_path = mask_lookup.get(image_stem)

    if mask_path is None:
        failed += 1
        continue

    try:

        with Image.open(mask_path) as image:
            mask = np.array(image)

        if mask.ndim != 2:
            raise ValueError("올바르지 않은 마스크 형식")

        pixel_counts = np.bincount(
            mask.ravel(),
            minlength=16
        )

        areas = {}

        for category, class_ids in CATEGORIES.items():

            pixels = sum(
                int(pixel_counts[class_id])
                for class_id in class_ids
            )

            if pixels < MIN_PIXELS:
                pixels = 0

            areas[category] = pixels

        total_pixels = sum(areas.values())

        result = {
            "filename": filename,
            "total_clothing_pixels": total_pixels
        }

        for category, pixels in areas.items():

            result[f"{category}_pixels"] = pixels

            result[f"{category}_present"] = int(
                pixels > 0
            )

            if total_pixels > 0:

                ratio = pixels / total_pixels

            else:

                ratio = 0.0

            result[f"{category}_ratio"] = ratio

        result["clothing_count"] = sum(
            pixels > 0
            for pixels in areas.values()
        )

        results.append(result)

    except Exception as error:

        failed += 1
        print("처리 실패:", filename, error)

    if index % 1000 == 0:

        print(
            f"진행: {index}/{len(color_df)}"
        )


# ==========================================
# 5. 면적비 데이터 저장
# ==========================================

df = pd.DataFrame(results)

if df.empty:
    raise RuntimeError("추출된 면적비 데이터가 없습니다.")

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 면적비 추출 완료 =====")

print("전체 데이터:", len(df))
print("처리 실패:", failed)


# ==========================================
# 6. 의류 종류별 면적비 통계
# ==========================================

summary = []

print("\n[의류 종류별 평균 면적비]")
print("2종류 이상의 의류가 있는 이미지 기준")

valid = df[df["clothing_count"] >= 2]

for category in CATEGORIES:

    present = valid[
        valid[f"{category}_present"] == 1
    ]

    ratios = present[f"{category}_ratio"]

    mean_ratio = ratios.mean()
    median_ratio = ratios.median()

    summary.append({
        "category": category,
        "count": len(present),
        "mean_ratio": mean_ratio,
        "median_ratio": median_ratio
    })

    print(
        f"{category:8s} : "
        f"평균 {mean_ratio * 100:.2f}% / "
        f"중앙값 {median_ratio * 100:.2f}%"
    )

pd.DataFrame(summary).to_csv(
    SUMMARY_CSV,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 7. 5가지 의류가 모두 있는 경우
# ==========================================

full_outfits = df[
    df["clothing_count"] == 5
]

print("\n[5가지 의류가 모두 있는 코디]")

print("데이터 개수:", len(full_outfits))

for category in CATEGORIES:

    mean_ratio = full_outfits[
        f"{category}_ratio"
    ].mean()

    print(
        f"{category:8s} : "
        f"{mean_ratio * 100:.2f}%"
    )


# ==========================================
# 8. 상의 + 하의 + 가방 조합 분석
# ==========================================

bag_outfits = df[
    (df["top_present"] == 1)
    & (df["bottom_present"] == 1)
    & (df["bag_present"] == 1)
    & (df["outer_present"] == 0)
    & (df["shoes_present"] == 0)
]

print("\n[상의 + 하의 + 가방 조합]")

print("데이터 개수:", len(bag_outfits))

if len(bag_outfits) > 0:

    for category in ["top", "bottom", "bag"]:

        mean_ratio = bag_outfits[
            f"{category}_ratio"
        ].mean()

        print(
            f"{category:8s} : "
            f"{mean_ratio * 100:.2f}%"
        )

else:

    print("정확히 일치하는 조합 데이터 없음")


# ==========================================
# 9. 면적비 계산 검증
# ==========================================

ratio_columns = [
    f"{category}_ratio"
    for category in CATEGORIES
]

nonempty = df[
    df["total_clothing_pixels"] > 0
]

ratio_sums = nonempty[
    ratio_columns
].sum(axis=1)

is_valid = np.allclose(
    ratio_sums.to_numpy(),
    1.0
)

print("\n[데이터 검증]")

print(
    "면적비 합계 검증:",
    "통과" if is_valid else "실패"
)

print("\n[저장된 파일]")

print(OUTPUT_CSV)
print(SUMMARY_CSV)

print("\n모든 작업이 완료되었습니다!")
