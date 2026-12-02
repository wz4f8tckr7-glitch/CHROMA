
from pathlib import Path
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# ==========================================
# 1. 프로젝트 경로 설정
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "dataset" / "training_data.csv"

MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. 학습 데이터 불러오기
# ==========================================

df = pd.read_csv(DATA_FILE)

FEATURES = [
    "L1", "a1", "b1",
    "L2", "a2", "b2"
]

TARGET = "harmony_raw"

df = df.dropna(
    subset=FEATURES + [TARGET]
).reset_index(drop=True)

X = df[FEATURES]

y = df[TARGET]


# ==========================================
# 3. 동일 의류 ID 그룹화
# ==========================================

groups = df["filename"].str.extract(
    r"(id_\d+)",
    expand=False
)

groups = groups.fillna(df["filename"])


# ==========================================
# 4. 학습 / 검증 / 테스트 데이터 분리
# ==========================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter.split(X, y, groups)
)

splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42
)

train_local, val_local = next(
    splitter2.split(
        X.iloc[train_val_idx],
        y.iloc[train_val_idx],
        groups.iloc[train_val_idx]
    )
)

train_idx = train_val_idx[train_local]
val_idx = train_val_idx[val_local]

X_train = X.iloc[train_idx]
X_val = X.iloc[val_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_val = y.iloc[val_idx]
y_test = y.iloc[test_idx]

print("=" * 50)
print("AI Personal Stylist - Model Training")
print("=" * 50)

print("전체 데이터:", len(X))
print("학습 데이터:", len(X_train))
print("검증 데이터:", len(X_val))
print("테스트 데이터:", len(X_test))


# ==========================================
# 5. 회귀 모델 설정
# ==========================================

models = {

    "Linear Regression":
        LinearRegression(),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            random_state=42
        ),

    "HistGradientBoosting":
        HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.08,
            random_state=42
        )
}


# ==========================================
# 6. 성능 평가 함수
# ==========================================

def evaluate(actual, predicted):

    r2 = r2_score(actual, predicted)

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual, predicted
        )
    )

    return r2, mae, rmse


# ==========================================
# 7. 모델 학습 및 비교
# ==========================================

results = []

best_model = None
best_name = None
best_r2 = -np.inf

for name, model in models.items():

    print("\n" + "-" * 50)
    print("학습 중:", name)

    start = time.time()

    model.fit(X_train, y_train)

    predicted = model.predict(X_val)

    r2, mae, rmse = evaluate(
        y_val, predicted
    )

    elapsed = time.time() - start

    results.append({
        "model": name,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "training_seconds": elapsed
    })

    print(f"R²: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"학습 시간: {elapsed:.2f}초")

    if r2 > best_r2:

        best_r2 = r2
        best_model = model
        best_name = name


# ==========================================
# 8. 모델 성능 비교표 저장
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "R2",
    ascending=False
)

results_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 모델 성능 비교 =====")

print(
    results_df.round(4).to_string(index=False)
)


# ==========================================
# 9. 최적 모델 재학습
# ==========================================

print("\n선택된 모델:", best_name)

X_final = X.iloc[train_val_idx]
y_final = y.iloc[train_val_idx]

best_model.fit(X_final, y_final)


# ==========================================
# 10. 최종 테스트
# ==========================================

test_predictions = best_model.predict(X_test)

test_r2, test_mae, test_rmse = evaluate(
    y_test,
    test_predictions
)

print("\n===== 최종 테스트 결과 =====")

print("최종 모델:", best_name)
print(f"R²: {test_r2:.4f}")
print(f"MAE: {test_mae:.4f}")
print(f"RMSE: {test_rmse:.4f}")

# 100점 척도에서의 오차 계산
actual_scores = np.clip(
    (y_test.to_numpy() + 1.5) / 3 * 100,
    0, 100
)

predicted_scores = np.clip(
    (test_predictions + 1.5) / 3 * 100,
    0, 100
)

score_mae = mean_absolute_error(
    actual_scores,
    predicted_scores
)

score_rmse = np.sqrt(
    mean_squared_error(
        actual_scores,
        predicted_scores
    )
)

print(f"100점 기준 MAE: {score_mae:.3f}점")
print(f"100점 기준 RMSE: {score_rmse:.3f}점")


# ==========================================
# 11. 최종 모델 저장
# ==========================================

joblib.dump(
    {
        "model": best_model,
        "model_name": best_name,
        "features": FEATURES,
        "test_r2": test_r2,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "score_mae": score_mae,
        "score_rmse": score_rmse
    },
    MODEL_DIR / "harmony_model.joblib"
)


# ==========================================
# 12. 실제값과 예측값 저장
# ==========================================

prediction_df = pd.DataFrame({
    "filename": df.iloc[test_idx]["filename"].to_numpy(),
    "actual_raw": y_test.to_numpy(),
    "predicted_raw": test_predictions,
    "actual_score": actual_scores,
    "predicted_score": predicted_scores,
    "absolute_error": np.abs(
        actual_scores - predicted_scores
    )
})

prediction_df.to_csv(
    MODEL_DIR / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 모델 저장 완료 =====")
print("harmony_model.joblib")
print("model_comparison.csv")
print("test_predictions.csv")

print("\n모든 머신러닝 학습이 완료되었습니다!")
