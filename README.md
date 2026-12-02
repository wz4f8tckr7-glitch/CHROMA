
<div align="center">

# C H R O M A .

### AI PERSONAL STYLIST

COLOR HARMONY · COMPOSITION · PERSONAL STYLE

**머신러닝 기반 의류 색채 조화도 예측 및 코디 추천 시스템**

![Python](https://img.shields.io/badge/Python-333333?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-333333?style=flat-square&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-333333?style=flat-square&logo=scikitlearn&logoColor=white)

2026 데이터과학과인공지능 기말 프로젝트  
고려대학교 디자인조형학부

</div>

---

## 01. About

CHROMA.는 색채 조화 이론과 머신러닝을 결합한
의류 색채 조화도 분석 및 코디 추천 소프트웨어입니다.

사용자가 등록한 의류 이미지에서 대표 색상을 추출하고,
색상 간의 조화도, 의류별 면적비, 주조색·보조색·강조색의
역할을 분석하여 색상 조합에 대한 정량적 지표를 제공합니다.

---

## 02. Main Features

### The Analysis — 색상 조화도 분석

- 의류 및 액세서리 이미지 등록
- K-means 기반 대표 색상 추출
- CIELAB 색공간 기반 색상 분석
- 머신러닝을 활용한 색채 조화도 예측
- 의류별 면적비 자동 추정 및 직접 조절
- 주조색·보조색·강조색 분석
- 원형 그래프 및 스타일링 분석 제공

### The Lookbook — AI 코디 추천

- 사용자가 보유한 의류 기반 코디 조합 생성
- 색채 조화도에 따른 추천 순위 제공
- AI 기반 이미지 배경 제거
- 수동 지우개 및 복원 브러시
- 색상 기반 이미지 분리
- 애니메이션 룩북 콜라주
- 룩북 PNG 이미지 저장

### Color Studio — 컬러 시뮬레이션

- 의류 색상 변경에 따른 조화도 예측
- 여러 의류의 색상 동시 변경
- 변경 전후 조화도 및 이미지 비교
- CIELAB 기반 이미지 색상 변환
- 부드러운 색상 전환 애니메이션
- 조화도 기반 색상 추천

---

## 03. Dataset

본 프로젝트에서는 DeepFashion-MultiModal
공개 의류 이미지 데이터셋을 활용하였습니다.

| 항목 | 수량 |
|---|---:|
| 전체 원본 이미지 | 44,096 |
| 의류 분할 마스크 | 12,701 |
| 실제 전처리 이미지 | 12,701 |
| 학습용 색상 쌍 데이터 | 38,116 |
| 학습 데이터 | 22,748 |
| 검증 데이터 | 7,867 |
| 테스트 데이터 | 7,501 |

원본 이미지와 분할 마스크를 활용하여 의류별 대표
RGB 색상 및 면적비를 추출하였습니다.

RGB 값을 CIELAB 색공간으로 변환한 후,
색채 조화 이론 기반의 목표값을 생성하여
회귀 모델의 학습에 활용하였습니다.

Dataset:
[DeepFashion-MultiModal](https://github.com/yumingj/DeepFashion-MultiModal)

---

## 04. Machine Learning

### Model Comparison

| Regression Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.7673 | 0.1535 | 0.2111 |
| Random Forest | 0.9799 | 0.0390 | 0.0620 |
| Gradient Boosting | 0.9799 | 0.0449 | 0.0621 |
| HistGradientBoosting | **0.9923** | **0.0260** | **0.0385** |

검증 데이터 기준 비교 결과입니다.
MAE와 RMSE는 원래 학습 목표값의 척도를 사용하였습니다.

### Final Model

**HistGradientBoosting Regressor**

| Evaluation Metric | Test Result |
|---|---:|
| R² | 0.9905 |
| MAE (100-point scale) | 0.890 |
| RMSE (100-point scale) | 1.419 |

위 성능은 색채 조화 이론에 기반하여 생성한
목표값에 대한 예측 성능이며, 실제 인간의 패션
선호도를 직접 예측한 결과는 아닙니다.

---

## 05. System Architecture

```mermaid
flowchart TD
    A[DeepFashion-MultiModal] --> B[Data Preprocessing]
    B --> C[RGB and CIELAB Extraction]
    C --> D[Harmony Target Generation]
    D --> E[Regression Model Training]
    E --> F[HistGradientBoosting]
    F --> G[Joblib Model]

    H[User Garment Images] --> I[Color Extraction]
    I --> J[Pairwise Harmony Prediction]
    G --> J

    J --> K[Area-weighted Evaluation]
    K --> L[Accent Color Evaluation]
    L --> M[Final Harmony Score]

    M --> N[The Analysis]
    M --> O[The Lookbook]
    M --> P[Color Studio]
```

---

## 06. Algorithm Development

기존의 색상 쌍 조화도 산술평균 방식은
각 의류의 면적 및 시각적 역할을 고려하지 못합니다.

이를 보완하기 위해 다음과 같은 추가 평가 알고리즘을
설계하였습니다.

- Area-weighted Harmony: 면적비 가중 조화도
- Color Role Classification: 색상 역할 판별
- Accent-aware Harmony: 강조색 고려 조화도
- Soft Accent Weight: 강조색 반영 비중의 점진적 감소
- Cohesion Gate: 기본 배색 조화도 기반 보상 제한

강조색 면적비 민감도 분석을 통해 특정 임계값
구간에서 발생하는 급격한 점수 변화 문제를 개선하였습니다.

| Evaluation | Before | After |
|---|---:|---:|
| Accent area 20.0% | 57.45 | 50.15 |
| Accent area 20.1% | 50.11 | 50.11 |
| Score difference | 7.34 | 0.04 |

---

## 07. Project Structure

```text
CHROMA/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── src/
│   ├── inspect_dataset.py
│   ├── extract_colors.py
│   ├── build_dataset.py
│   ├── analyze_dataset.py
│   ├── generate_training_data.py
│   ├── extract_area_ratios.py
│   ├── color_harmony.py
│   ├── color_roles.py
│   ├── accent_harmony.py
│   ├── train_model.py
│   ├── predict_harmony.py
│   ├── image_processor.py
│   ├── recommend_outfit.py
│   ├── simulate_color.py
│   └── test_accent_harmony.py
│
└── models/
    ├── model_comparison.csv
    └── accent_comparison.csv
```

---

## 08. Installation

### Clone Repository

```bash
git clone https://github.com/wz4f8tckr7-glitch/CHROMA.git
cd CHROMA
```

### Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
python3 -m pip install -r requirements.txt
```

---

## 09. Dataset Preparation & Model Training

데이터셋 이용 조건 및 저장소 용량을 고려하여
원본 데이터셋, 전처리 데이터 및 학습된 모델 파일은
공개 저장소에 포함하지 않았습니다.

공식 DeepFashion-MultiModal 저장소에서
데이터셋을 내려받아 다음과 같이 구성합니다.

```text
dataset/
├── images/
├── parsing/
└── labels/
```

이후 프로젝트 최상위 폴더에서 다음 스크립트를
순서대로 실행합니다.

```bash
python3 src/inspect_dataset.py
python3 src/build_dataset.py
python3 src/analyze_dataset.py
python3 src/generate_training_data.py
python3 src/extract_area_ratios.py
python3 src/train_model.py
```

강조색 평가 알고리즘의 비교 실험은 다음 명령어로
실행할 수 있습니다.

```bash
python3 src/test_accent_harmony.py
```

---

## 10. Run Application

필요한 데이터 전처리 및 모델 학습을 완료한 후
다음 명령어를 실행합니다.

```bash
streamlit run app.py
```

브라우저에서 다음 주소로 접속합니다.

http://localhost:8501

이미지 배경 제거 모델을 처음 사용하는 경우
추가 모델 다운로드를 위한 인터넷 연결이 필요합니다.

---

## 11. Technologies

| Category | Technology |
|---|---|
| Programming Language | Python |
| Development Environment | VS Code, macOS |
| Machine Learning | scikit-learn |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow, scikit-image |
| Background Removal | rembg |
| Model Serialization | joblib |
| Web Application | Streamlit |
| Interface Design | HTML, CSS, JavaScript |
| Version Control | Git, GitHub |

---

## 12. Limitations

- 색채 조화 이론에 기반한 학습 목표값을 사용하였습니다.
- 실제 인간의 미적 판단에 대한 별도의 검증이 필요합니다.
- 대표 색상 중심의 분석으로 의류의 형태, 소재,
  패턴 및 광택을 충분히 반영하지 못합니다.
- 의류 면적비는 데이터셋 기반 추정값입니다.
- 액세서리 면적비 및 강조색 평가 기준은
  실험적으로 설정한 값입니다.
- 복잡한 착용 사진의 자동 이미지 분리에는
  한계가 존재합니다.

CHROMA.는 사용자의 미적 판단을 대체하기보다
다양한 색상 조합의 탐색과 비교를 지원하는
보조적 의사결정 도구를 지향합니다.

---

## 13. References

- [DeepFashion-MultiModal](https://github.com/yumingj/DeepFashion-MultiModal)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Scikit-image Documentation](https://scikit-image.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [rembg](https://github.com/danielgatis/rembg)
- [Pillow Documentation](https://pillow.readthedocs.io/)

---

<div align="center">

## CHROMA.

Your wardrobe, reimagined.

2026 · DATA SCIENCE & ARTIFICIAL INTELLIGENCE

KOREA UNIVERSITY

</div>
