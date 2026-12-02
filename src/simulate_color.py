
from predict_harmony import predict_outfit
from predict_harmony import hex_to_rgb


# ==========================================
# 1. 포인트 컬러 변경 시뮬레이션
# ==========================================

def simulate_color(outfit, category, new_rgb):

    if category not in outfit:
        raise ValueError(
            "해당 의류가 코디에 존재하지 않습니다."
        )

    original_outfit = outfit.copy()

    modified_outfit = outfit.copy()

    modified_outfit[category] = new_rgb

    before = predict_outfit(original_outfit)

    after = predict_outfit(modified_outfit)

    difference = round(
        after["total_score"]
        - before["total_score"],
        2
    )

    return {
        "category": category,
        "before_score": before["total_score"],
        "after_score": after["total_score"],
        "difference": difference,
        "original_outfit": original_outfit,
        "modified_outfit": modified_outfit,
        "before_pairs": before["pair_results"],
        "after_pairs": after["pair_results"]
    }


# ==========================================
# 2. 여러 포인트 컬러 비교
# ==========================================

def compare_colors(outfit, category, colors):

    results = []

    for name, rgb in colors.items():

        result = simulate_color(
            outfit,
            category,
            rgb
        )

        results.append({
            "color_name": name,
            "rgb": rgb,
            "score": result["after_score"],
            "difference": result["difference"]
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results


# ==========================================
# 3. 테스트
# ==========================================

if __name__ == "__main__":

    outfit = {
        "상의": hex_to_rgb("#E6DDCC"),
        "하의": hex_to_rgb("#283B59"),
        "아우터": hex_to_rgb("#A28C73"),
        "신발": hex_to_rgb("#F5F5F5"),
        "가방": hex_to_rgb("#332C28")
    }

    colors = {
        "블랙": hex_to_rgb("#202020"),
        "화이트": hex_to_rgb("#F5F5F5"),
        "버건디": hex_to_rgb("#702D42"),
        "레드": hex_to_rgb("#AA263B"),
        "네이비": hex_to_rgb("#283B59"),
        "올리브": hex_to_rgb("#647A56"),
        "베이지": hex_to_rgb("#D5C4A1"),
        "브라운": hex_to_rgb("#332C28")
    }

    original = predict_outfit(outfit)

    print("=" * 50)
    print("AI Personal Stylist - Color Simulation")
    print("=" * 50)

    print(
        "기존 코디 조화도:",
        original["total_score"]
    )

    results = compare_colors(
        outfit,
        "가방",
        colors
    )

    print("\n[가방 색상 변경 결과]")

    for rank, item in enumerate(results, 1):

        print(
            f"{rank}위 | "
            f"{item['color_name']} | "
            f"{item['score']}점 | "
            f"변화량: {item['difference']:+.2f}"
        )

    print("\n컬러 시뮬레이션 테스트 완료!")
