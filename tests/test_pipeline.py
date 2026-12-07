
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def test_required_libraries():
    assert pd.__version__ is not None
    assert np.__version__ is not None

def test_random_forest_model():
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    X = [[10, 20], [20, 30], [30, 40], [40, 50]]
    y = ["low", "low", "high", "high"]

    model.fit(X, y)
    predictions = model.predict([[15, 25]])

    assert predictions[0] in ["low", "high"]
