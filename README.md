# Wine Quality Classification (Gaussian Naive Bayes and comparison)

Coursework project from NTI. It predicts the quality score (3 to 8) of a wine from 11 physico-chemical measurements.

## Files
- `Gaussian_Naive_Bayes_Wine_Quality.ipynb`: the full notebook, already run, outputs saved.
- `WineQT.csv`: the dataset (1143 rows, Wine Quality dataset, "WineQT" version from Kaggle).

## What the notebook does
1. Loads and inspects the data, drops the `Id` column and 125 exact duplicate rows (1018 rows left).
2. EDA: class distribution, correlation heatmap.
3. One stratified 80/20 split (`random_state=42`) shared by all models.
4. Compares: majority-class baseline, Gaussian Naive Bayes, Logistic Regression (scaled), Random Forest, Gradient Boosting (default settings, no tuning).
5. 5-fold stratified cross-validation for the same models.
6. Bonus from the assignment: generating synthetic wines from the Naive Bayes parameters, with a note on why they are unrealistic.

## Results (from the saved notebook run)
| Model | Test accuracy | Test macro-F1 | 5-fold CV accuracy (mean +- std) |
|---|---|---|---|
| Majority-class baseline | 0.426 | 0.100 | 0.425 +- 0.001 |
| Gaussian Naive Bayes | 0.505 | 0.276 | 0.534 +- 0.030 |
| Logistic Regression | 0.598 | 0.304 | 0.595 +- 0.025 |
| Random Forest | 0.583 | 0.286 | 0.608 +- 0.029 |
| Gradient Boosting | 0.520 | 0.290 | 0.563 +- 0.031 |

## What this means
- Always guessing quality 5 gives 42.6% accuracy. Gaussian Naive Bayes gets 50.5% on the test split, so it is better than guessing, but only modestly.
- Logistic Regression and Random Forest reach about 60%. That is better, but still far from a model you would rely on.
- Macro-F1 is low for all models (under 0.31). The rare qualities (3, 4, 8) have very few examples (1, 7 and 3 in the test split) and are almost never predicted correctly.
- The test set is only 204 rows, so one split is noisy. The gaps between Logistic Regression, Random Forest and Gradient Boosting are close to the fold-to-fold spread, so do not read too much into their ranking.
- Naive Bayes assumes features are independent given the class, which is not true here (for example density, alcohol and acidity are correlated). That is the likely reason it is weaker. This is an explanation, not something tested here.

## Limitations
- No hyperparameter tuning, no feature engineering, default settings only.
- Quality is treated as unordered classes. Treating it as an ordered score (regression, or grouping into low/medium/high) would probably suit it better.
- Duplicates were removed before splitting, but near-duplicate wines may still sit in both train and test.
- Quality ratings are subjective, which limits how well any model can do.

## Run it
```
pip install -r requirements.txt
jupyter notebook Gaussian_Naive_Bayes_Wine_Quality.ipynb
```
Tested with scikit-learn 1.7.2 and pandas 2.3.3.
