# Kepler Exoplanet Classification (Work in Progress)

A Python machine-learning project using the NASA Kepler cumulative dataset (`cumulative.csv`) to classify `CONFIRMED` exoplanets vs. `FALSE POSITIVE` signals without Kepler's vetting flags.

## What's Done So Far (`Kepler exoplanet.ipynb`)
 Filtered out the 2,248 unlabeled `CANDIDATE` rows (saved separately) and dropped NASA's vetting flags (`koi_fpflag_*`, `koi_score`, `koi_pdisposition`) along with IDs and empty columns.
- Applied a 80/20 train-test split before fitting median imputation (`SimpleImputer`) and feature scaling (`StandardScaler`) strictly on the training set.
- Trained a baseline Logistic Regression classifier (`CONFIRMED = 1`, `FALSE POSITIVE = 0`):
  - **Accuracy:** 0.9092 (vs. 0.6865 majority-class baseline, n = 1,464)
  - **Confirmed Exoplanets:** Precision = 0.85, Recall = 0.86, F1 = 0.86
  - **False Positives:** Precision = 0.94, Recall = 0.93, F1 = 0.93

## Planned Next Steps
- Compare Logistic Regression against Decision Tree and Random Forest.
- Test removing the `_err1`/`_err2` uncertainty columns plus `ra`, `dec`, and `koi_time0bk` to check which features drive predictions.
- Redo the train/test split grouped by `kepid` so planets orbiting the same star do not end up in both training and testing (otherwise the model sees identical star measurements in both sets).
- Score the 2,248 `CANDIDATE` rows as leads for further checking (not confirmed planets).

## Tools Used
Python, pandas, scikit-learn

## Data
Download `cumulative.csv` from the NASA Exoplanet Archive and place it in the same folder as `Kepler exoplanet.ipynb`.
