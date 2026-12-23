"""Small functions used in more than one notebook. Malignant = 1, benign = 0."""
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def get_cv_risks(model, X, y, seed):
    """Predict each patient's cancer risk with 5-fold cross-validation.

    Every patient is predicted by a model that did not see them in training.
    """
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probabilities = cross_val_predict(model, X, y, cv=folds, method="predict_proba")
    return probabilities[:, 1]      # column 1 = probability of malignant


def find_cutoff(y, risks, max_missed=0.01):
    """Find the highest cut-off that misses at most 1% of the cancers."""
    cancer_risks = sorted(risks[y == 1])
    allowed_misses = int(max_missed * len(cancer_risks))
    return cancer_risks[allowed_misses]


def check_cutoff(y, risks, cutoff):
    """Count what happens if every patient below the cut-off is ruled out."""
    ruled_out = risks < cutoff

    cancers = (y == 1).sum()
    benign = (y == 0).sum()
    cancers_missed = (ruled_out & (y == 1)).sum()
    benign_ruled_out = (ruled_out & (y == 0)).sum()

    return {
        "cancers": cancers,
        "cancers missed": cancers_missed,
        "sensitivity": (cancers - cancers_missed) / cancers,
        "benign": benign,
        "benign ruled out": benign_ruled_out,
        "specificity": benign_ruled_out / benign,
    }
