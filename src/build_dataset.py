
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
from skimage.color import rgb2lab

# 1. 프로젝트 경로 설정
ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "images"
PARSING_DIR = ROOT / "dataset" / "parsing"
OUTPUT_FILE = ROOT / "dataset" / "clothing_colors.csv"

# 2. 의류 종류별 마스크 번호
CATEGORIES = {
    "top": [1],
    "bottom": [3, 5],
    "outer": [2],
    "shoes": [11],
    "bag": [12]
}

# 3. 이미지와 마스크 연결
images = sorted(IMAGE_DIR.rglob("*.jpg"))
masks = sorted(PARSING_DIR.rglob("*.png"))

image_dict = {file.stem: file for file in images}

matched = []

for mask in masks:
    image_name = mask.stem.removesuffix("_segm")

    if image_name in image_dict:
        matched.append((image_dict[image_name], mask))

# 4. 대표 색상 추출 함수
def extract_color(image, mask, label_ids):

    region = np.isin(mask, label_ids)
    pixels = image[region]

    if len(pixels) < 100:
        return None

    rgb = np.rint(np.mean(pixels, axis=0))
    rgb = rgb.astype(int)

    return tuple(int(value) for value in rgb)


# 5. RGB를 CIELAB 색상으로 변환
def convert_to_lab(rgb):

    rgb_array = np.array(rgb, dtype=float)
    rgb_array = rgb_array.reshape(1, 1, 3) / 255.0

    lab = rgb2lab(rgb_array)[0, 0]

    return lab


# 6. 전체 이미지 분석
records = []
failed = 0

print("===== 전체 데이터셋 분석 시작 =====")
print("분석 대상:", len(matched))

for index, (image_path, mask_path) in enumerate(matched, 1):

    try:
        with Image.open(image_path) as img:
            image = np.array(img.convert("RGB"))

        with Image.open(mask_path) as segm:
            mask = np.array(segm)

        if image.shape[:2] != mask.shape:
            failed += 1
            continue

        record = {
            "filename": image_path.name
        }

        detected = 0

        for category, label_ids in CATEGORIES.items():

            rgb = extract_color(image, mask, label_ids)

            if rgb is not None:

                r, g, b = rgb
                L, a, b_lab = convert_to_lab(rgb)

                record[f"{category}_R"] = r
                record[f"{category}_G"] = g
                record[f"{category}_B"] = b

                record[f"{category}_L"] = L
                record[f"{category}_a"] = a
                record[f"{category}_b"] = b_lab

                record[f"{category}_hex"] = (
                    "#{:02X}{:02X}{:02X}".format(r, g, b)
                )

                record[f"{category}_present"] = 1

                detected += 1

            else:

                for column in ["R", "G", "B", "L", "a", "b", "hex"]:
                    record[f"{category}_{column}"] = None

                record[f"{category}_present"] = 0

        record["clothing_count"] = detected

        records.append(record)

    except Exception as error:
        failed += 1
        print("처리 오류:", image_path.name, error)

    if index % 500 == 0 or index == len(matched):
        print(f"진행 상황: {index}/{len(matched)}")


# 7. CSV 파일로 저장
df = pd.DataFrame(records)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# 8. 최종 결과 출력
print("\n===== 데이터셋 제작 완료 =====")
print("저장된 데이터 개수:", len(df))
print("데이터 열 개수:", len(df.columns))
print("처리 실패:", failed)
print("저장 위치:", OUTPUT_FILE)

print("\n[의류 종류별 감지 개수]")

for category in CATEGORIES:
    column = f"{category}_present"

    if column in df.columns:
        print(category, ":", df[column].sum())

print("\n모든 작업이 완료되었습니다!")
