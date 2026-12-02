
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "images"
PARSING_DIR = ROOT / "dataset" / "parsing"

# 의류 종류와 마스크 영역 번호
CATEGORIES = {
    "상의": [1],
    "하의": [3, 5],
    "아우터": [2],
    "신발": [11],
    "가방": [12]
}

# 이미지 및 마스크 연결
images = sorted(IMAGE_DIR.rglob("*.jpg"))
masks = sorted(PARSING_DIR.rglob("*.png"))

image_dict = {file.stem: file for file in images}

matched = []

for mask in masks:
    image_name = mask.stem.removesuffix("_segm")

    if image_name in image_dict:
        matched.append((image_dict[image_name], mask))

# 의류 대표 색상 추출 함수
def extract_color(image, mask, label_ids):

    region = np.isin(mask, label_ids)
    pixels = image[region]

    if len(pixels) < 100:
        return None

    rgb = np.mean(pixels, axis=0)
    rgb = np.rint(rgb).astype(int)

    return tuple(rgb)


# RGB를 HEX 색상 코드로 변환
def rgb_to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(*rgb)


print("===== 의류 색상 추출 테스트 =====")
print("연결된 데이터:", len(matched))

# 첫 번째 사진 5장으로 테스트
for image_path, mask_path in matched[:5]:

    with Image.open(image_path) as img:
        image = np.array(img.convert("RGB"))

    with Image.open(mask_path) as segm:
        mask = np.array(segm)

    if image.shape[:2] != mask.shape:
        print("크기 불일치:", image_path.name)
        continue

    print("\n파일:", image_path.name)

    for category, label_ids in CATEGORIES.items():

        rgb = extract_color(image, mask, label_ids)

        if rgb is not None:
            print(category, "RGB:", rgb,
                  "HEX:", rgb_to_hex(rgb))
        else:
            print(category, ": 감지되지 않음")

print("\n색상 추출 테스트 완료!")
