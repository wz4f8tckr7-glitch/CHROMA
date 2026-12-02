
import numpy as np


# CIELAB 색상을 명도, 채도, 색상각으로 변환
def lab_to_lch(lab):

    L, a, b = lab

    C = np.sqrt(a ** 2 + b ** 2)
    h = np.degrees(np.arctan2(b, a)) % 360

    return L, C, h


# 색상각에 의한 조화 효과
def hue_effect(L, C, h):

    EC = 0.5 + 0.5 * np.tanh(-2 + 0.5 * C)

    HS = (
        -0.08
        - 0.14 * np.sin(np.radians(h + 50))
        - 0.07 * np.sin(np.radians(2 * h + 90))
    )

    x = (90 - h) / 10

    EY = (
        (0.22 * L - 12.8) / 10
        * np.exp(x - np.exp(x))
    )

    return EC * (HS + EY)


# Ou & Luo (2006)의 두 색상 조화도 계산
def calculate_harmony(lab1, lab2):

    L1, a1, b1 = lab1
    L2, a2, b2 = lab2

    _, C1, h1 = lab_to_lch(lab1)
    _, C2, h2 = lab_to_lch(lab2)

    delta_C = C1 - C2

    delta_ab = (
        (a1 - a2) ** 2
        + (b1 - b2) ** 2
    )

    delta_H = np.sqrt(
        max(0, delta_ab - delta_C ** 2)
    )

    delta_chromatic = np.sqrt(
        delta_H ** 2
        + (delta_C / 1.46) ** 2
    )

    # 색도 효과
    HC = (
        0.04
        + 0.53 * np.tanh(
            0.8 - 0.045 * delta_chromatic
        )
    )

    # 명도 효과
    L_sum = L1 + L2
    delta_L = abs(L1 - L2)

    HL_sum = (
        0.28
        + 0.54 * np.tanh(
            -3.88 + 0.029 * L_sum
        )
    )

    HL_diff = (
        0.14
        + 0.15 * np.tanh(
            -2 + 0.2 * delta_L
        )
    )

    HL = HL_sum + HL_diff

    # 색상각 효과
    HH = (
        hue_effect(L1, C1, h1)
        + hue_effect(L2, C2, h2)
    )

    return float(HC + HL + HH)


# 사용자에게 보여줄 100점 척도로 변환
def harmony_to_score(harmony):

    score = (harmony + 1.5) / 3.0 * 100

    return float(np.clip(score, 0, 100))
