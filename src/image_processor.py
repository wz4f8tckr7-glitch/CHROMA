
import numpy as np

from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, lab2rgb


# ==========================================
# 1. RGB와 HEX 색상 변환
# ==========================================

def rgb_to_hex(rgb):

    return "#{:02X}{:02X}{:02X}".format(
        *[int(np.clip(round(v), 0, 255)) for v in rgb]
    )


def hex_to_rgb(hex_color):

    hex_color = hex_color.lstrip("#")

    return tuple(
        int(hex_color[i:i + 2], 16)
        for i in (0, 2, 4)
    )


# ==========================================
# 2. 이미지 전처리
# ==========================================

def prepare_pixels(image_file):

    image = Image.open(image_file)

    image = ImageOps.exif_transpose(image)

    image = image.convert("RGBA")

    # 연산 속도를 위한 이미지 크기 축소
    image.thumbnail((400, 400))

    data = np.array(image)

    rgb = data[:, :, :3]

    alpha = data[:, :, 3]

    height, width = rgb.shape[:2]

    # 사진 가장자리의 일부 제외
    margin_y = int(height * 0.05)
    margin_x = int(width * 0.05)

    region = np.zeros(
        (height, width),
        dtype=bool
    )

    region[
        margin_y:height - margin_y,
        margin_x:width - margin_x
    ] = True

    valid_mask = (alpha > 128) & region

    pixels = rgb[valid_mask]

    if len(pixels) == 0:

        raise ValueError(
            "분석할 이미지 픽셀이 없습니다."
        )

    # 이미지 모서리에서 배경색 추정
    patch = max(
        1,
        min(height, width) // 20
    )

    corners = np.concatenate([
        rgb[:patch, :patch].reshape(-1, 3),
        rgb[:patch, -patch:].reshape(-1, 3),
        rgb[-patch:, :patch].reshape(-1, 3),
        rgb[-patch:, -patch:].reshape(-1, 3)
    ])

    background = np.median(
        corners,
        axis=0
    )

    # 모서리 색상이 유사한지 확인
    corner_distances = np.linalg.norm(
        corners.astype(float) - background,
        axis=1
    )

    uniform_background = (
        np.median(corner_distances) < 15
    )

    # 투명 배경이 아닌 이미지에서만
    # 단순 배경색 제거 시도
    if uniform_background and np.all(alpha == 255):

        distances = np.linalg.norm(
            pixels.astype(float) - background,
            axis=1
        )

        foreground = pixels[distances > 25]

        # 과도한 픽셀 제거 방지
        if len(foreground) >= len(pixels) * 0.2:

            pixels = foreground

    # 최대 12,000개 픽셀 사용
    if len(pixels) > 12000:

        rng = np.random.default_rng(42)

        indices = rng.choice(
            len(pixels),
            size=12000,
            replace=False
        )

        pixels = pixels[indices]

    return pixels


# ==========================================
# 3. K-means 기반 다중 색상 추출
# ==========================================

def extract_color_palette(
    image_file,
    n_colors=5
):

    if n_colors < 1:

        raise ValueError(
            "색상 개수는 1개 이상이어야 합니다."
        )

    pixels = prepare_pixels(image_file)

    # RGB를 CIELAB 색공간으로 변환
    lab_pixels = rgb2lab(
        pixels.reshape(-1, 1, 3) / 255.0
    ).reshape(-1, 3)

    unique_count = len(
        np.unique(pixels, axis=0)
    )

    cluster_count = min(
        n_colors,
        unique_count
    )

    # K-means 모델 생성
    kmeans = KMeans(
        n_clusters=cluster_count,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(
        lab_pixels
    )

    centers = kmeans.cluster_centers_

    counts = np.bincount(
        labels,
        minlength=cluster_count
    )

    # CIELAB 중심값을 RGB로 변환
    rgb_centers = lab2rgb(
        centers.reshape(-1, 1, 3)
    ).reshape(-1, 3)

    rgb_centers = np.clip(
        np.round(rgb_centers * 255),
        0,
        255
    ).astype(int)

    palette = []

    for index in range(cluster_count):

        rgb = tuple(
            int(v)
            for v in rgb_centers[index]
        )

        ratio = (
            counts[index] / len(labels)
        )

        palette.append({
            "rgb": rgb,
            "hex": rgb_to_hex(rgb),
            "ratio": float(ratio),
            "percentage": round(
                ratio * 100, 2
            )
        })

    # 색상 비중이 높은 순서로 정렬
    palette.sort(
        key=lambda item: item["ratio"],
        reverse=True
    )

    return palette


# ==========================================
# 4. 대표 색상 추출
# 기존 app.py와 호환되는 함수
# ==========================================

def extract_image_color(image_file):

    palette = extract_color_palette(
        image_file,
        n_colors=5
    )

    return palette[0]["rgb"]


# ==========================================
# 5. 개별 이미지 테스트
# ==========================================

if __name__ == "__main__":

    import sys

    if len(sys.argv) < 2:

        print(
            "사용법: python3 src/image_processor.py 이미지경로"
        )

        sys.exit(0)

    image_path = sys.argv[1]

    palette = extract_color_palette(
        image_path
    )

    print("=" * 50)
    print("CHROMA. - K-means Color Extraction")
    print("=" * 50)

    print("\n[주요 색상 분석 결과]")

    for rank, color in enumerate(
        palette, 1
    ):

        print(
            f"{rank}위 | "
            f"{color['hex']} | "
            f"RGB: {color['rgb']} | "
            f"비율: {color['percentage']:.2f}%"
        )

    print(
        "\n최종 대표 색상:",
        palette[0]["hex"]
    )

    print("\n색상 추출 완료!")
