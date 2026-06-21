# Titanic: Linear Regression và Logistic Regression from Scratch

Folder này chứa code hoàn chỉnh cho 2 bài toán:

1. **Classification**: dự đoán `Survived` bằng **Logistic Regression from scratch**.
2. **Regression**: dự đoán `Fare` bằng **Linear/Ridge Regression from scratch**.

Code được tối ưu hơn bản một-file trước ở các điểm chính:

- Tách project thành nhiều module rõ ràng trong `src/`.
- Không dùng `sklearn` cho model, scaler, split hay metrics.
- Logistic Regression dùng Newton/IRLS tự viết thay vì gradient descent thuần để hội tụ nhanh và ổn định hơn.
- Có L2 regularization để giảm overfitting.
- Tự tuning `alpha` và `threshold` bằng cross-validation.
- Feature engineering mạnh hơn: `Title`, `FamilySize`, `Deck`, `TicketPrefix`, `TicketGroupSize`, `AgeBin`, `FareBin`, `FamilyID`, interaction giữa `Sex`, `Pclass`, `Title`, `AgeBin`, `Embarked`.

## Cấu trúc thư mục

```text
titanic_regression_classification_from_scratch_optimized/
├── data/
│   ├── train.csv
│   └── test.csv
├── outputs/
│   ├── validation_report.json
│   ├── logistic_test_predictions.csv
│   ├── linear_test_fare_predictions.csv
│   ├── logistic_tuning_grid.csv
│   └── linear_tuning_grid.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── metrics.py
│   └── utils.py
├── run.py
└── requirements.txt
```

## Cách chạy

Cài thư viện:

```bash
pip install -r requirements.txt
```

Chạy toàn bộ pipeline:

```bash
python run.py
```

Sau khi chạy, xem kết quả trong folder `outputs/`.

## Kết quả đầu ra

- `outputs/validation_report.json`: báo cáo metric, tham số tốt nhất và số lượng feature.
- `outputs/logistic_test_predictions.csv`: dự đoán `Survived` cho `test.csv`.
- `outputs/linear_test_fare_predictions.csv`: dự đoán `Fare` cho `test.csv`.
- `outputs/logistic_tuning_grid.csv`: toàn bộ kết quả tuning Logistic Regression.
- `outputs/linear_tuning_grid.csv`: toàn bộ kết quả tuning Linear/Ridge Regression.


## Kết quả validation hiện tại

Sau khi chạy tuning trong folder này, kết quả hiện tại là:

- **Logistic Regression classification (`Survived`)**
  - Best `alpha`: `300.0`
  - Best threshold: `0.52`
  - Cross-validation accuracy: `0.8496`
  - Holdout accuracy: `0.8539`

- **Linear/Ridge Regression (`Fare`)**
  - Best `alpha`: `3.0`
  - Cross-validation RMSE: `29.5636`
  - Holdout RMSE: `18.8492`

## Ghi chú quan trọng

Accuracy cao hay thấp phụ thuộc cách chia validation. Vì `test.csv` không có nhãn `Survived`, code tối ưu dựa trên cross-validation trong `train.csv`.

Bản này vẫn giữ đúng yêu cầu "from scratch": tự code Logistic Regression, Linear Regression, scaler, split dữ liệu và metrics bằng `numpy`.
