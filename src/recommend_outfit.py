
from itertools import product, combinations
from math import prod

from predict_harmony import predict_pair
from predict_harmony import hex_to_rgb


# ==========================================
# 1. 최적 코디 추천 함수
# ==========================================

def recommend_outfits(wardrobe, top_k=5):

    categories = [
        category
        for category, items in wardrobe.items()
        if items
    ]

    if len(categories) < 2:
        raise ValueError(
            "최소 두 종류의 의류가 필요합니다."
        )

    item_lists = [
        wardrobe[category]
        for category in categories
    ]

    total_combinations = prod(
        len(items) for items in item_lists
    )

    if total_combinations > 100000:
        raise ValueError(
            "가능한 조합이 너무 많습니다. "
            "등록한 의류 개수를 줄여 주세요."
        )

    results = []

    # 같은 색상 쌍을 반복 계산하지 않도록 저장
    pair_cache = {}

    for selected_items in product(*item_lists):

        outfit = dict(
            zip(categories, selected_items)
        )

        pair_scores = []

        for item1, item2 in combinations(
            selected_items, 2
        ):

            rgb1 = tuple(item1["rgb"])
            rgb2 = tuple(item2["rgb"])

            cache_key = tuple(
                sorted([rgb1, rgb2])
            )

            if cache_key not in pair_cache:

                pair_cache[cache_key] = predict_pair(
                    rgb1, rgb2
                )

            pair_scores.append(
                pair_cache[cache_key]
            )

        total_score = (
            sum(pair_scores) / len(pair_scores)
        )

        results.append({
            "outfit": outfit,
            "score": round(total_score, 2)
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return {
        "total_combinations": total_combinations,
        "recommendations": results[:top_k]
    }


# ==========================================
# 2. 테스트용 옷장 데이터
# ==========================================

if __name__ == "__main__":

    wardrobe = {

        "상의": [
            {
                "name": "아이보리 셔츠",
                "rgb": hex_to_rgb("#E6DDCC")
            },
            {
                "name": "레드 티셔츠",
                "rgb": hex_to_rgb("#AA263B")
            },
            {
                "name": "블랙 니트",
                "rgb": hex_to_rgb("#202020")
            }
        ],

        "하의": [
            {
                "name": "네이비 팬츠",
                "rgb": hex_to_rgb("#283B59")
            },
            {
                "name": "베이지 팬츠",
                "rgb": hex_to_rgb("#B5A898")
            },
            {
                "name": "차콜 슬랙스",
                "rgb": hex_to_rgb("#404040")
            }
        ],

        "아우터": [
            {
                "name": "브라운 재킷",
                "rgb": hex_to_rgb("#A28C73")
            },
            {
                "name": "그레이 코트",
                "rgb": hex_to_rgb("#606060")
            }
        ],

        "신발": [
            {
                "name": "화이트 스니커즈",
                "rgb": hex_to_rgb("#F5F5F5")
            },
            {
                "name": "블랙 로퍼",
                "rgb": hex_to_rgb("#252525")
            }
        ],

        "가방": [
            {
                "name": "브라운 가방",
                "rgb": hex_to_rgb("#332C28")
            },
            {
                "name": "버건디 가방",
                "rgb": hex_to_rgb("#702D42")
            }
        ]
    }

    result = recommend_outfits(
        wardrobe,
        top_k=5
    )

    print("=" * 50)
    print("AI Personal Stylist - Recommendation")
    print("=" * 50)

    print(
        "전체 코디 조합:",
        result["total_combinations"]
    )

    for rank, recommendation in enumerate(
        result["recommendations"], 1
    ):

        print("\n" + "-" * 50)

        print(
            f"{rank}위 - "
            f"{recommendation['score']}점"
        )

        for category, item in (
            recommendation["outfit"].items()
        ):

            print(category, ":", item["name"])

    print("\nAI 코디 추천 테스트 완료!")
