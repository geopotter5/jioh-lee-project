# KBO 선수 커리어 및 2027 성적 예측

## 실행

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_2027_model.py
.\.venv\Scripts\python.exe prediction_app.py
```

브라우저에서 `http://127.0.0.1:5000`을 열면 커리어 분석을, `http://127.0.0.1:5000/prediction`을 열면 2027 성적 예측을 사용할 수 있습니다.

## 예측 모델

`train_2027_model.py`는 타자와 투수의 연도별 기록으로 Ridge, Random Forest, Extra Trees, Histogram Gradient Boosting 회귀 모델을 비교합니다. 최근 시즌 기준 2년 뒤 성적을 학습하고, 2022–2025년의 시간 순서 검증에서 종목별 허용 오차 내 적중률과 R²를 측정합니다. 선택한 모델과 평가 결과는 `kbo_2027_models.joblib`에 저장되고 웹 앱에서 불러옵니다.

허용 오차는 타자의 경기 ±15, 타석 ±75, 타율 ±0.025, 홈런 ±5, 타점 ±15이며, 투수의 경기 ±10, 이닝 ±25, ERA ±0.75, WHIP ±0.15, 승·패 ±3, 삼진 ±30, 세이브·홀드 ±8입니다. 회귀 모델의 점수는 선택한 허용 오차에 따라 달라지므로, R²와 항목별 MAE도 함께 확인해야 합니다.

예측은 2025 시즌 기록이 있는 선수에 한해 제공됩니다. 데이터에 2026년 기록이 없으므로, 2025년 기록을 기준으로 2027년을 추정합니다. 화면에 표시되는 적중률은 항목별 허용 오차 안에 들어온 예측의 비율이며 실제 성적을 보장하지 않습니다.
