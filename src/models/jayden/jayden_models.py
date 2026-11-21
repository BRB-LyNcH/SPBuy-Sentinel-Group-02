"""
Joshua's models (PBI-07 / PBI-08): two independent regression models.

    jay_polyreg_v0  Polynomial Regression
                    - models non-linear relationships using polynomial features
                    - explores the effect of polynomial degree on prediction performance

    jay_svr_v0      Support Vector Regression (SVR)
                    - uses an RBF kernel to capture complex non-linear relationships
                    - evaluates an alternative approach to non-linear regression

Interface:

    from src.models.jayden_models import train_and_log
    results = train_and_log(table, batch_tag="base")  # table = build_model_table(...)

Config comes from environment variables, never hard-coded:
    MLFLOW_TRACKING_URI   MLflow server URL. If unset, models are trained but not logged.

Run standalone from the repo root:
    python -m src.models.jayden_models
"""