from __future__ import annotations

import joblib

from prediction_model import DATA_FILES, MODEL_FILE, TARGET_YEAR, load_data, train_bundle


def main() -> None:
    data_by_type = {player_type: load_data(player_type) for player_type in DATA_FILES}
    bundle = train_bundle(data_by_type)
    joblib.dump(bundle, MODEL_FILE, compress=3)

    labels = {"hitter": "타자", "pitcher": "투수"}
    for player_type, model_info in bundle["models"].items():
        evaluation = model_info["evaluation"]
        print(
            f"{labels[player_type]} 모델: {model_info['model_name']} "
            f"(학습 표본 {model_info['training_samples']}개)"
        )
        print(
            f"  시간순 교차검증 허용 오차 내 적중률: "
            f"{evaluation['accuracy_within_tolerance']:.1%}"
        )
        print(f"  평균 R²: {evaluation['mean_r2']:.3f}")
        for target, mae in evaluation["mae_by_target"].items():
            print(f"  {target} MAE: {mae:.3f}, R²: {evaluation['r2_by_target'][target]:.3f}")
        if evaluation["accuracy_within_tolerance"] < 0.8:
            print("  참고: 현재 허용 오차 기준의 적중률은 80%에 미치지 못합니다.")

        print("  알고리즘 비교:")
        for name, result in model_info["model_comparison"].items():
            print(
                f"    {name}: 적중률 {result['accuracy_within_tolerance']:.1%}, "
                f"평균 R² {result['mean_r2']:.3f}"
            )

    print(f"{TARGET_YEAR} 예측 모델 저장 완료: {MODEL_FILE.name}")


if __name__ == "__main__":
    main()
