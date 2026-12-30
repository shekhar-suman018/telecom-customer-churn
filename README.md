# Telecom customer churn prediction

How well can billing and service information identify customers who are likely to leave? This analysis compares logistic regression and random forests on [IBM's Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).

**The selected model scored 0.8460 ROC-AUC on 1,761 held-out customers.** At a threshold of 0.50, it flagged 371 of 467 customers who left. It also flagged 345 customers who stayed.

## Contract length and churn

| Contract | Customers | Left | Churn rate |
| --- | ---: | ---: | ---: |
| Month-to-month | 3,875 | 1,655 | 42.71% |
| One year | 1,473 | 166 | 11.27% |
| Two year | 1,695 | 48 | 2.83% |

Monthly customers account for 1,655 of the 1,869 departures. The sample shows an association. Customers who choose longer contracts may also differ in tenure and service mix.

## Four models on the same split

| Model | Features | Training CV AUC | Test AUC | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic regression | All 19 | 0.8438 | 0.8460 | 51.82% | 79.44% |
| Random forest | All 19 | 0.8434 | 0.8426 | 55.72% | 74.09% |
| Logistic regression | Reduced 8 | 0.8397 | 0.8399 | 51.08% | 80.73% |
| Random forest | Reduced 8 | 0.8377 | 0.8332 | 54.74% | 70.45% |

The top two cross-validation scores differ by only 0.0004. At the fixed threshold, full logistic regression identified 25 more departures than the full forest at the cost of 70 extra false alarms. A retention team could use the cost of contacting a customer and the value of a successful intervention to choose a threshold on validation data.

[Download the model comparison and confusion counts](results.csv)

## Reproduce the analysis

Use Python 3.12 in a fresh virtual environment. From the repository directory, run

    python -m pip install -r requirements.txt
    python churn.py

The script downloads the original CSV, verifies its checksum, prints both tables and writes results.csv. To reuse a downloaded file, run `python churn.py --csv Telco-Customer-Churn.csv`. Keep the original line endings for checksum verification.

## Evaluation design

- Split the 7,043 customers into 5,282 training and 1,761 test rows, stratified by churn with seed 42. Exclude the customer identifier.
- Convert blank total charges to missing values. Fit median imputation, scaling and one-hot encoding within each training fold.
- Compare all predictors with an eight-field subset covering tenure, contract, monthly charges, internet service, tech support, online security, payment method and paperless billing.
- Use balanced class weights and rank models by mean ROC-AUC across five stratified training folds. Report the same held-out split for each model. The selected model missed 96 departures and correctly cleared 949 customers who stayed.

This is a reconstruction using a fixed split of sample data. A future deployment would need evaluation on later customer cohorts.
