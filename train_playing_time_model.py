from __future__ import annotations

import joblib

from playing_time_model import MODEL_FILE, train_playing_time_model
from prediction_model import load_data


def main() -> None:
    bundle = train_playing_time_model(load_data("hitter"))
    joblib.dump(bundle, MODEL_FILE, compress=3)

    print(f"선택 모델: {bundle['model_name']}")
    print(
        f"개발 검증({', '.join(map(str, bundle['development_years']))}) "
        f"MAE {bundle['development_metrics']['mae_pa']:.1f} PA, "
        f"100타석 정확도 {bundle['development_metrics']['accuracy_100_pa']:.1%}, "
        f"균형 정확도 {bundle['development_metrics']['balanced_accuracy_100_pa']:.1%}"
    )
    print("모델 비교 (시간 순서 개발 검증):")
    for name, metrics in sorted(
        bundle["model_comparison"].items(),
        key=lambda item: item[1]["mae_pa"],
    ):
        print(
            f"  {name}: MAE {metrics['mae_pa']:.1f} PA, "
            f"100타석 정확도 {metrics['accuracy_100_pa']:.1%}, "
            f"균형 정확도 {metrics['balanced_accuracy_100_pa']:.1%}"
        )

    holdout = bundle["holdout_metrics"]
    print(
        f"{bundle['holdout_year']}년 최종 홀드아웃 "
        f"(표본 {holdout['samples']}): MAE {holdout['mae_pa']:.1f} PA, "
        f"100타석 정확도 {holdout['accuracy_100_pa']:.1%}, "
        f"균형 정확도 {holdout['balanced_accuracy_100_pa']:.1%}, "
        f"R² {holdout['r2_pa']:.3f}"
    )
    if holdout["accuracy_100_pa"] < 0.8 or holdout["balanced_accuracy_100_pa"] < 0.8:
        print("참고: 최종 홀드아웃에서 80% 기준을 충족하지 못했습니다.")
    print(f"모델 저장 완료: {MODEL_FILE.name}")


if __name__ == "__main__":
    main()
