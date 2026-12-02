
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import joblib

from skimage.color import rgb2lab
from color_harmony import harmony_to_score


# ==========================================
# 1. 학습된 AI 모델 불러오기
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "harmony_model.joblib"

model_data = joblib.load(MODEL_PATH)

MODEL = model_data["model"]

FEATURES = model_data["features"]


# ==========================================
# 2. RGB 색상을 CIELAB으로 변환
# ==========================================

def convert_rgb_to_lab(rgb):

    rgb_array = np.array(rgb, dtype=float)

    rgb_array = rgb_array.reshape(1, 1, 3) / 255.0

    lab = rgb2lab(rgb_array)[0, 0]

    return tuple(float(value) for value in lab)


# ==========================================
# 3. HEX 색상을 RGB로 변환
# ==========================================

def hex_to_rgb(hex_color):

    hex_color = hex_color.lstrip("#")

    return tuple(
        int(hex_color[i:i + 2], 16)
        for i in (0, 2, 4)
    )


# ==========================================
# 4. 두 색상의 AI 조화도 예측
# ==========================================

def predict_pair(rgb1, rgb2):

    lab1 = convert_rgb_to_lab(rgb1)

    lab2 = convert_rgb_to_lab(rgb2)

    # 학습 데이터와 동일한 입력 순서
    if lab1 > lab2:
        lab1, lab2 = lab2, lab1

    values = list(lab1) + list(lab2)

    input_data = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    predicted_raw = MODEL.predict(input_data)[0]

    score = harmony_to_score(predicted_raw)

    return round(score, 2)


# ==========================================
# 5. 전체 코디 조화도 예측
# ==========================================

def predict_outfit(outfit):

    if len(outfit) < 2:
        raise ValueError(
            "최소 2개의 의류가 필요합니다."
        )

    pair_results = []

    for item1, item2 in combinations(outfit.items(), 2):

        category1, rgb1 = item1
        category2, rgb2 = item2

        score = predict_pair(rgb1, rgb2)

        pair_results.append({
            "item1": category1,
            "item2": category2,
            "score": score
        })

    total_score = np.mean([
        pair["score"]
        for pair in pair_results
    ])

    return {
        "total_score": round(float(total_score), 2),
        "pair_results": pair_results
    }


# ==========================================
# 6. AI 예측 기능 테스트
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("AI Personal Stylist - Prediction Test")
    print("=" * 50)

    print("사용 모델:", model_data["model_name"])

    test_outfits = {

        "코디 A": {
            "상의": hex_to_rgb("#E6DDCC"),
            "하의": hex_to_rgb("#283B59"),
            "아우터": hex_to_rgb("#A28C73"),
            "신발": hex_to_rgb("#F5F5F5"),
            "가방": hex_to_rgb("#332C28")
        },

        "코디 B": {
            "상의": hex_to_rgb("#AA263B"),
            "하의": hex_to_rgb("#7154A0"),
            "아우터": hex_to_rgb("#F28C28"),
            "신발": hex_to_rgb("#9EC746"),
            "가방": hex_to_rgb("#0077FF")
        },

        "코디 C": {
            "상의": hex_to_rgb("#202020"),
            "하의": hex_to_rgb("#404040"),
            "아우터": hex_to_rgb("#606060"),
            "신발": hex_to_rgb("#E5E5E5"),
            "가방": hex_to_rgb("#303030")
        }
    }

    for name, outfit in test_outfits.items():

        result = predict_outfit(outfit)

        print("\n" + "-" * 50)

        print(name)

        print(
            "전체 조화도:",
            result["total_score"],
            "/ 100"
        )

        print("\n[의류 조합별 조화도]")

        for pair in result["pair_results"]:

            print(
                pair["item1"],
                "+",
                pair["item2"],
                ":",
                pair["score"]
            )

    print("\nAI 예측 테스트 완료!")
