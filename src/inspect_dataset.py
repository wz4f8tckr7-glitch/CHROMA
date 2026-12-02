
from pathlib import Path
from PIL import Image
import numpy as np

# 프로젝트 폴더 위치 설정
ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "images"
PARSING_DIR = ROOT / "dataset" / "parsing"
LABEL_DIR = ROOT / "dataset" / "labels"

# 파일 목록 불러오기
images = sorted(IMAGE_DIR.rglob("*.jpg"))
masks = sorted(PARSING_DIR.rglob("*.png"))
labels = sorted(LABEL_DIR.rglob("*.txt"))

print("=" * 45)
print("AI Personal Stylist - Dataset Inspection")
print("=" * 45)

# 데이터 개수 확인
print("의류 이미지 개수:", len(images))
print("파싱 마스크 개수:", len(masks))
print("라벨 파일 개수:", len(labels))

# 이미지와 마스크 연결
image_dict = {file.stem: file for file in images}

matched = []

for mask in masks:
    image_name = mask.stem.removesuffix("_segm")

    if image_name in image_dict:
        matched.append((image_dict[image_name], mask))

print("서로 대응하는 이미지와 마스크:", len(matched))

# 첫 번째 이미지 확인
if images:
    with Image.open(images[0]) as img:
        print("\n[이미지 정보]")
        print("파일 이름:", images[0].name)
        print("이미지 크기:", img.size)
        print("이미지 모드:", img.mode)

# 첫 번째 마스크 확인
if masks:
    with Image.open(masks[0]) as mask:
        mask_array = np.array(mask)

        print("\n[파싱 마스크 정보]")
        print("파일 이름:", masks[0].name)
        print("마스크 크기:", mask.size)
        print("마스크 모드:", mask.mode)
        print("배열 형태:", mask_array.shape)

        if mask_array.ndim == 2:
            print("영역 번호:", np.unique(mask_array))
        else:
            colors = np.unique(
                mask_array.reshape(-1, mask_array.shape[-1]),
                axis=0
            )
            print("영역 색상:", colors[:30])

# 라벨 파일 확인
print("\n[라벨 파일 목록]")

for file in labels:
    print(file.name)

print("\n" + "=" * 45)
print("데이터셋 검사 완료")
print("=" * 45)
