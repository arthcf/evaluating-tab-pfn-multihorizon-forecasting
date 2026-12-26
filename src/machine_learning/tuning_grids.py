"""Search grids of the paper, shared by the submitted and the revised tuning."""

GRIDS = {
    "XGBoost": {
        "n_estimators": [100, 300, 500],
        "max_depth": [3, 4, 6],
        "learning_rate": [0.001, 0.01, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 5],
    },
    "CatBoost": {
        "iterations": [100, 300, 500],
        "depth": [3, 4, 6],
        "learning_rate": [0.001, 0.01, 0.1],
        "l2_leaf_reg": [3, 5],
        "random_strength": [1, 5],
    },
    "Ridge": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
        "solver": ["auto", "svd", "cholesky"],
    },
    "MLP-50": {
        "hidden_layer_sizes": [(50,), (100,), (50, 50)],
        "activation": ["relu", "tanh"],
        "alpha": [0.0001, 0.001, 0.01],
        "learning_rate_init": [0.001, 0.01],
        "solver": ["adam", "lbfgs"],
    },
}

# Settings kept fixed during the search and in the final models
BASE_PARAMS = {
    "XGBoost": {"objective": "reg:squarederror", "random_state": 42},
    "CatBoost": {"random_state": 42, "verbose": 0},
    "Ridge": {"random_state": 42},
    "MLP-50": {"max_iter": 500, "early_stopping": True, "random_state": 42, "learning_rate": "adaptive"},
}
