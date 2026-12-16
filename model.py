"""Same split, pipeline and GridSearchCV setup as the notebook."""
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["petal length (cm)", "petal width (cm)"]


def train():
    iris = load_iris(as_frame=True)
    X, y = iris.frame[FEATURES], iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
        {
            "knn__n_neighbors": list(range(1, 22, 2)),
            "knn__weights": ["uniform", "distance"],
            "knn__p": [1, 2],
        },
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    )
    grid.fit(X_train, y_train)
    return {
        "model": grid.best_estimator_,
        "params": grid.best_params_,
        "cv_accuracy": grid.best_score_,
        "test_accuracy": grid.score(X_test, y_test),
        "names": [str(n) for n in iris.target_names],
        "X": X, "y": y, "X_train": X_train, "y_train": y_train,
    }
