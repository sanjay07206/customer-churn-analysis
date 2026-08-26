# Customer Churn Prediction & Retention Analysis

Predicting which telecom customers are likely to churn, and identifying the key drivers behind it, to help the business act before customers leave.

**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
**Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customer records

---

## Problem

A telecom company is losing **26.5%** of its customers to churn. Acquiring a new customer costs significantly more than retaining an existing one, so the business needs to know *which* customers are likely to leave — and *why* — early enough to intervene.

## Approach

1. Cleaned and prepared the dataset (fixed `TotalCharges` formatting, handled missing values)
2. Performed exploratory data analysis on contract type, tenure, services, and billing
3. Encoded categorical features and built two classification models: Logistic Regression and Random Forest
4. Addressed class imbalance (73% retained / 27% churned) using class weighting, prioritizing **recall** over raw accuracy — since missing an at-risk customer costs more than a false alarm
5. Validated model results against feature coefficients to confirm which factors drive churn

## Key Insights

| Finding | Detail |
|---|---|
| Contract type | Month-to-month customers churn at **42.7%**, vs **2.8%** for two-year contracts |
| Tenure | Churn is heavily concentrated in a customer's **first 10 months** |
| Internet service | Fiber optic customers churn at **41.9%**, nearly 2x DSL customers |
| Tech support | Customers without TechSupport churn at **41.6%**, vs **15.2%** with it |
| Model confirmation | Tenure and contract length were the strongest churn-reducing predictors |

## Model Results

| Model | Accuracy | Churn Recall | Churn Precision |
|---|---|---|---|
| Logistic Regression | 78.6% | 0.52 | 0.62 |
| Random Forest | 78.5% | 0.48 | 0.63 |
| **Logistic Regression (Balanced)** | 73.1% | **0.79** | 0.50 |

The balanced model trades some accuracy for a large gain in recall — catching **79% of actual churners** (up from 52%), which matters more for a retention use case where a missed churner is a lost customer.

## Recommendations

1. Target new, month-to-month customers in their **first 3 months** with proactive retention offers — the highest-risk window
2. Bundle free or discounted **TechSupport** for Fiber optic customers to offset their elevated churn rate
3. Incentivize **contract upgrades** (month-to-month → 1-year) with a discount, since contract length is the strongest retention lever in the model

## Business Impact

The balanced model identifies **79% of at-risk customers**, giving the business a much wider window to intervene compared to the baseline (52%). Even retaining 20% of correctly-flagged at-risk customers through targeted offers would meaningfully reduce the ~1,869 customers lost to churn in this dataset, protecting recurring monthly revenue.

## Project Structure

```
├── Customer_Churn_Prediction_Analysis.ipynb   # Full notebook: cleaning, EDA, modeling
├── WA_Fn-UseC_-Telco-Customer-Churn.csv        # Dataset
└── README.md
```

## Next Steps

- Try additional models (XGBoost, SMOTE for oversampling) to improve precision without sacrificing recall
- Build a Power BI/Tableau dashboard for stakeholders to explore churn drivers interactively
- Deploy the model as a simple API or Streamlit app for real-time churn scoring
