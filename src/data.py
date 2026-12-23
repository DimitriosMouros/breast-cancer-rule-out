"""Load the data and split it into training and test patients."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data():
    """Return the 30 features (X) and the diagnosis (y), with malignant = 1."""
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = 1 - data.target      # the original has malignant = 0, so we flip it
    return X, y


def get_split():
    """Return the same train/test split every time (80% train, 20% test)."""
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
