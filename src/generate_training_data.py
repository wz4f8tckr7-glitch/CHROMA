
from pathlib import Path
from itertools import combinations

import pandas as pd

from color_harmony import calculate_harmony
from color_harmony import harmony_to_score

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "dataset" / "clothing_colors.csv"

OUTPUT_FILE = ROOT / "dataset" / "training_data.csv"

CATEGORIES = [
    "top",
    "bottom",
    "outer",
    "shoes",
    "bag"
]

df = pd.read_csv(INPUT_FILE)

records = []

print("===== 머신러닝 학습 데이터 생성 =====")
print("원본 데이터:", len(df))

for index, row in df.iterrows():

    available = []

    # 존재하는 의류의 색상 정보 가져오기
    for category in CATEGORIES:

        if row[f"{category}_present"] == 1:

            lab = (
                float(row[f"{category}_L"]),
                float(row[f"{category}_a"]),
                float(row[f"{category}_b"])
            )

            available.append((category, lab))

    # 모든 두 색상 조합 생성
    for item1, item2 in combinations(available, 2):

        category1, lab1 = item1
        category2, lab2 = item2

        # 색상 입력 순서 통일
        if lab1 > lab2:

            lab1, lab2 = lab2, lab1
            category1, category2 = category2, category1

        # 논문 기반 조화도 산출
        harmony = calculate_harmony(lab1, lab2)

        score = harmony_to_score(harmony)

        record = {
            "filename": row["filename"],

            "category1": category1,
            "category2": category2,

            "L1": lab1[0],
            "a1": lab1[1],
            "b1": lab1[2],

            "L2": lab2[0],
            "a2": lab2[1],
            "b2": lab2[2],

            "harmony_raw": harmony,
            "harmony_score": score
        }

        records.append(record)

    if (index + 1) % 1000 == 0:
        print(f"진행: {index + 1}/{len(df)}")


# 학습 데이터 저장
training_df = pd.DataFrame(records)

training_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 학습 데이터 생성 완료 =====")

print("전체 학습 데이터:", len(training_df))

print("\n[조화도 점수 통계]")

print(
    training_df["harmony_score"]
    .describe()
    .round(3)
)

print("\n[학습 데이터 미리보기]")

print(training_df.head())

print("\n저장 위치:", OUTPUT_FILE)

print("\n모든 작업이 완료되었습니다!")
