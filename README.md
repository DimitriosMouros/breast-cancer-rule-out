# Safe rule-out of breast malignancy from nuclear morphology

**Author:** Dimitrios Mouros · [GitHub](https://github.com/DimitriosMouros)

**A model using 30 measurements of cell nuclei ruled out 93% of benign patients on a locked test set, but missed 1 of 42 cancers, just short of its 99% sensitivity target. A dataset this small can't show that such a rule-out is safe.**

![Every test patient and the rule-out cut-off](figures/04_test_rule_out.png)

## Background
In a fine needle aspirate, a thin needle draws cells from a breast mass and the cells are examined under a microscope. Most masses in this dataset are benign, so a test that could safely rule out cancer would spare many patients further procedures. Missing a cancer is far worse than a false alarm, so overall accuracy is the wrong yardstick. What matters is how many benign patients can be ruled out while almost every cancer is still caught.

## Research questions
1. **Safe rule-out:** If a model must detect ≥99% of malignant tumours, what fraction of benign patients could safely skip further work-up?
2. **Feature families:** Is malignancy better detected by the typical nucleus (mean), the most abnormal nuclei (worst), or their variability (error)?

## Data
Breast Cancer Wisconsin (Diagnostic) dataset: 569 fine needle aspirate samples (212 malignant, 357 benign), 30 features (10 nuclear properties × mean / error / worst).
Source: Street, Wolberg & Mangasarian (1993), *Nuclear feature extraction for breast tumor diagnosis*, via `sklearn.datasets.load_breast_cancer`.

## Pre-specified analysis decisions
These were fixed before any modelling:
1. The target is relabelled so **malignant = 1**, making sensitivity the proportion of cancers detected.
2. One **locked test set** (20%, stratified by diagnosis, `random_state=42`), used only in the final analysis.
3. **Primary metric for Q1:** specificity at ≥99% sensitivity, with a bootstrap 95% confidence interval.
4. **Primary metric for Q2:** cross-validated ROC-AUC per feature family, on the training set only.

## Methods
- **Feature families:** the same model on each family, with 5-fold cross-validation repeated 10 times. The families are compared on the same 50 folds.
- **Model choice:** logistic regression, SVM, random forest and gradient boosting, tuned and compared with cross-validation on the training set. The rule was to take the simplest model within one standard error of the best AUC. It selected an SVM, with logistic regression only just outside the limit.
- **Cut-off:** chosen with cross-validation on the training set, as the highest value that still catches ≥99% of cancers. It is then applied unchanged to the test set.
- **Uncertainty:** a bootstrap interval for specificity, and an exact binomial interval for sensitivity, because the bootstrap doesn't work when no cancers are missed.

## Results

### Q1: The target was narrowly missed, and the test set is too small to settle it

| Model (locked test set) | AUC | Cancers missed | Sensitivity (exact 95% CI) | Benign ruled out | Specificity (bootstrap 95% CI) |
|---|---|---|---|---|---|
| **SVM, all 30 features (primary)** | 0.996 | 1 of 42 | 97.6% (87.4–99.9) | 67 of 72 | **93.1% (87.5–98.6)** |
| Logistic regression, all 30 | 0.996 | 0 of 42 | 100% (91.6–100) | 60 of 72 | 83.3% (75.0–91.7) |
| SVM, 10 *worst* features only | 0.997 | 0 of 42 | 100% (91.6–100) | 24 of 72 | 33.3% (22.2–44.4) |

Repeating the whole procedure on 100 other random splits gave 99.2% sensitivity and 88.6% specificity on average. No cancer was missed in 73 splits and at least one was missed in 27.

![Results over 100 random splits](figures/04_random_splits.png)

### Q2: *Error* is clearly weakest, and *worst* isn't proven better than *mean*

| Feature family | AUC, logistic regression | AUC, random forest |
|---|---|---|
| mean (10) | 0.985 | 0.982 |
| error (10) | 0.929 | 0.941 |
| worst (10) | 0.991 | 0.983 |
| all 30 | 0.994 | 0.988 |

The gap between *worst* and *mean* is only 0.006 AUC with logistic regression and 0.002 with random forest. That is smaller than the spread between folds (about 0.009), so I don't claim a real difference.

![AUC by feature family](figures/02_feature_groups.png)

### The two questions together: AUC hides the patients who matter
The *worst* features alone match the full model on AUC, yet they rule out only 33% of benign patients instead of 93%. A few cancers look benign on those 10 features and force the cut-off almost to zero. Two models with the same AUC can differ greatly in clinical usefulness.

## Limitations
- **Small test set.** With 42 cancers, even zero misses would only show that sensitivity is above 91.6%. Putting the lower confidence limit near 99% takes about 300 cancers with no misses.
- **One source, early 1990s.** There is no external validation, and modern imaging may differ.
- **High cancer rate.** 37% of these samples are malignant. Predictive values and calibrated risks won't carry over to a setting where cancer is rarer.
- **The 100 random splits are exploratory.** They reuse the same patients and were run after the main result.
- **Early look at the data.** Average values of three features were viewed on the full dataset before the split was made. They didn't influence any modelling choice.
- ***Error* is a standard error.** It depends on how many nuclei were measured, so it's an imperfect measure of variability.
- **This is a research exercise, not clinical advice.**

## Repository

| Path | Contents |
|---|---|
| `notebooks/01_data_exploration.ipynb` | What the features measure, redundancy, PCA |
| `notebooks/02_feature_families.ipynb` | Question 2 |
| `notebooks/03_model_development.ipynb` | Model comparison and selection |
| `notebooks/04_rule_out_analysis.ipynb` | Question 1, the only modelling use of the test set |
| `src/` | `data.py` loads and splits the data; `helpers.py` has three small functions for the cut-off |
| `figures/`, `results/` | Saved figures and result tables |

## How to reproduce
With Python 3.14 (the version used here):

```
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order, 01 to 04. Notebook 03 takes several minutes; the others are quicker.
