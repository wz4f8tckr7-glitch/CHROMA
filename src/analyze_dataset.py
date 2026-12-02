
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "dataset" / "clothing_colors.csv"
)

categories = [
    "top",
    "bottom",
    "outer",
    "shoes",
    "bag"
]

columns = [
    f"{category}_present"
    for category in categories
]

print("===== 학습 데이터 구성 분석 =====")

print("\n[의류 개수별 데이터 분포]")
print(
    df["clothing_count"]
    .value_counts()
    .sort_index()
)

print("\n[상의와 하의가 모두 있는 데이터]")

top_bottom = df[
    (df["top_present"] == 1)
    & (df["bottom_present"] == 1)
]

print(len(top_bottom))

print("\n[5가지 의류가 모두 있는 데이터]")

full_outfit = df[
    df[columns].sum(axis=1) == 5
]

print(len(full_outfit))

print("\n[의류 조합별 데이터 개수]")

combinations = (
    df.groupby(columns)
    .size()
    .sort_values(ascending=False)
)

for combination, count in combinations.items():

    names = [
        category
        for category, present
        in zip(categories, combination)
        if present == 1
    ]

    name = " + ".join(names)

    if not name:
        name = "의류 없음"

    print(name, ":", count)

print("\n분석 완료!")
