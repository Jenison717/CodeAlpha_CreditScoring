# Credit Scoring Model

Predicts whether an applicant is creditworthy from financial-history features.

## Dataset

The script generates a reproducible synthetic financial dataset with 5,000 applicants and the following features:

- annual income
- debt-to-income ratio
- payment-history score
- credit utilization
- late-payment count
- credit age
- savings ratio

The synthetic data is saved to `data/financial_history.csv`.

## Model

The script compares Logistic Regression and Random Forest models. The model with the best ROC-AUC on the test set is saved.

## Run

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 src\train.py
```

Outputs:

- `output/metrics.json`
- `output/confusion_matrix.png`
- `output/best_model.joblib`
