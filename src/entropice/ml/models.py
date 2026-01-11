"""Training helper to create and configure ML models with hyperparameter search."""

from dataclasses import dataclass, field
from typing import TypedDict

import scipy.stats
import xarray as xr
from cuml.ensemble import RandomForestClassifier, RandomForestRegressor
from cuml.neighbors import KNeighborsClassifier, KNeighborsRegressor
from entropy import ESPAClassifier
from scipy.stats._distn_infrastructure import rv_continuous_frozen, rv_discrete_frozen
from xgboost.sklearn import XGBClassifier, XGBRegressor

from entropice.ml.dataset import TrainingSet
from entropice.utils.types import Task


class Distribution(TypedDict):
    """Distribution specification for hyperparameter optimization."""

    distribution: str
    low: float | int
    high: float | int


type HPConfig = dict[str, Distribution | list]
type SupportedModel = (
    ESPAClassifier
    | XGBClassifier
    | XGBRegressor
    | RandomForestClassifier
    | RandomForestRegressor
    | KNeighborsClassifier
    | KNeighborsRegressor
)


@dataclass(frozen=True)
class ModelHPOConfig:
    """Model - Hyperparameter Optimization Configuration."""

    model: SupportedModel
    hp_config: HPConfig
    fit_params: dict[str, object] = field(default_factory=dict)

    @property
    def search_space(self) -> dict[str, list | rv_continuous_frozen | rv_discrete_frozen]:
        """Convert the HPConfig into a search space dictionary usable by sklearn's RandomizedSearchCV."""
        search_space = {}
        for key, dist in self.hp_config.items():
            if isinstance(dist, list):
                search_space[key] = dist
                continue
            assert hasattr(scipy.stats, dist["distribution"]), (
                f"Unknown distribution type for {key}: {dist['distribution']}"
            )
            distfn = getattr(scipy.stats, dist["distribution"])
            search_space[key] = distfn(dist["low"], dist["high"])
        return search_space


# Hardcode Search Settings for now
espa_hpconfig: HPConfig = {
    "eps_cl": {"distribution": "loguniform", "low": 1e-11, "high": 1e-6},
    "eps_e": {"distribution": "loguniform", "low": 1e4, "high": 1e8},
    "initial_K": {"distribution": "randint", "low": 400, "high": 800},
}
xgboost_hpconfig: HPConfig = {
    "learning_rate": {"distribution": "loguniform", "low": 1e-3, "high": 1e-1},
    "n_estimators": {"distribution": "randint", "low": 50, "high": 2000},
}
rf_hpconfig: HPConfig = {
    "max_depth": {"distribution": "randint", "low": 5, "high": 50},
    "n_estimators": {"distribution": "randint", "low": 50, "high": 1000},
}
knn_hpconfig: HPConfig = {
    "n_neighbors": {"distribution": "randint", "low": 10, "high": 200},
    "weights": ["uniform", "distance"],  # Categorical parameter
}


def get_model_hpo_config(model: str, task: Task, **model_kwargs) -> ModelHPOConfig:
    """Create a model and its hyperparameter optimization configuration based on the specified model type and task.

    Args:
        model (str): The type of model to create. Supported values are "espa", "xgboost", "rf", and "knn".
        task (Task): The type of task to perform. Supported values are "classifier" and "regressor".
    Kwargs:
        model_kwargs: Additional keyword arguments to pass to the model constructor.

    Returns:
        ModelHPOConfig: A dataclass containing the model instance, hyperparameter configuration, and any fit parameters.

    """
    model_type = "classifier" if task in ("binary", "count_regimes", "density_regimes") else "regressor"
    match (model, model_type):
        case ("espa", "classifier"):
            clf = ESPAClassifier(20, 0.1, 0.1, robust=True, **model_kwargs)
            fit_params = {"max_iter": 300}
            return ModelHPOConfig(clf, espa_hpconfig, fit_params)
        case ("xgboost", "classifier"):
            clf = XGBClassifier(
                objective="multi:softprob" if task != "binary" else "binary:logistic",
                eval_metric="mlogloss" if task != "binary" else "logloss",
                tree_method="hist",
                max_depth=10,
                device="gpu",
                **model_kwargs,
            )
            return ModelHPOConfig(clf, xgboost_hpconfig)
        case ("xgboost", "regressor"):
            reg = XGBRegressor(
                objective="reg:squarederror",
                eval_metric="rmse",
                tree_method="hist",
                max_depth=10,
                device="gpu",
                **model_kwargs,
            )
            return ModelHPOConfig(reg, xgboost_hpconfig)
        case ("rf", "classifier"):
            clf = RandomForestClassifier(split_criterion="entropy", **model_kwargs)
            return ModelHPOConfig(clf, rf_hpconfig)
        case ("rf", "regressor"):
            reg = RandomForestRegressor(split_criterion="variance", **model_kwargs)
            return ModelHPOConfig(reg, rf_hpconfig)
        case ("knn", "classifier"):
            clf = KNeighborsClassifier(**model_kwargs)
            return ModelHPOConfig(clf, knn_hpconfig)
        case ("knn", "regressor"):
            reg = KNeighborsRegressor(**model_kwargs)
            return ModelHPOConfig(reg, knn_hpconfig)
        case _:
            raise ValueError(f"Unsupported model/task combination: {model}/{task}")


def extract_espa_feature_importance(model: ESPAClassifier, training_data: TrainingSet) -> xr.Dataset:
    """Extract the inner state of a trained ESPAClassifier as an xarray Dataset."""
    # Annotate the state with xarray metadata
    boxes = list(range(model.K_))
    box_centers = xr.DataArray(
        model.S_.cpu().numpy(),
        dims=["feature", "box"],
        coords={"feature": training_data.feature_names, "box": boxes},
        name="box_centers",
        attrs={"description": "Centers of the boxes in feature space."},
    )
    box_assignments = xr.DataArray(
        model.Lambda_.cpu().numpy(),
        dims=["class", "box"],
        coords={"class": training_data.target_labels, "box": boxes},
        name="box_assignments",
        attrs={"description": "Assignments of samples to boxes."},
    )
    feature_weights = xr.DataArray(
        model.W_.cpu().numpy(),
        dims=["feature"],
        coords={"feature": training_data.feature_names},
        name="feature_weights",
        attrs={"description": "Feature weights for each box."},
    )
    state = xr.Dataset(
        {
            "box_centers": box_centers,
            "box_assignments": box_assignments,
            "feature_weights": feature_weights,
        },
        attrs={
            "description": "Inner state of the best ESPAClassifier from RandomizedSearchCV.",
        },
    )
    return state


def extract_xgboost_feature_importance(model: XGBClassifier | XGBRegressor, training_data: TrainingSet) -> xr.Dataset:
    """Extract feature importance from a trained XGBoost model as an xarray Dataset."""
    # Extract XGBoost-specific information
    # Get the underlying booster
    booster = model.get_booster()

    # Feature importance with different importance types
    # Note: get_score() returns dict with keys like 'f0', 'f1', etc. (feature indices)
    importance_weight = booster.get_score(importance_type="weight")
    importance_gain = booster.get_score(importance_type="gain")
    importance_cover = booster.get_score(importance_type="cover")
    importance_total_gain = booster.get_score(importance_type="total_gain")
    importance_total_cover = booster.get_score(importance_type="total_cover")

    # Create aligned arrays for all features (including zero-importance)
    def align_importance(importance_dict, features):
        """Align importance dict to feature list, filling missing with 0.

        XGBoost returns feature indices (f0, f1, ...) as keys, so we need to map them.
        """
        return [importance_dict.get(f"f{i}", 0.0) for i in range(len(features))]

    feature_importance_weight = xr.DataArray(
        align_importance(importance_weight, training_data.feature_names),
        dims=["feature"],
        coords={"feature": training_data.feature_names},
        name="feature_importance_weight",
        attrs={"description": "Number of times a feature is used to split the data across all trees."},
    )
    feature_importance_gain = xr.DataArray(
        align_importance(importance_gain, training_data.feature_names),
        dims=["feature"],
        coords={"feature": training_data.feature_names},
        name="feature_importance_gain",
        attrs={"description": "Average gain across all splits the feature is used in."},
    )
    feature_importance_cover = xr.DataArray(
        align_importance(importance_cover, training_data.feature_names),
        dims=["feature"],
        coords={"feature": training_data.feature_names},
        name="feature_importance_cover",
        attrs={"description": "Average coverage across all splits the feature is used in."},
    )
    feature_importance_total_gain = xr.DataArray(
        align_importance(importance_total_gain, training_data.feature_names),
        dims=["feature"],
        coords={"feature": training_data.feature_names},
        name="feature_importance_total_gain",
        attrs={"description": "Total gain across all splits the feature is used in."},
    )
    feature_importance_total_cover = xr.DataArray(
        align_importance(importance_total_cover, training_data.feature_names),
        dims=["feature"],
        coords={"feature": training_data.feature_names},
        name="feature_importance_total_cover",
        attrs={"description": "Total coverage across all splits the feature is used in."},
    )

    # Store tree information
    n_trees = booster.num_boosted_rounds()

    state = xr.Dataset(
        {
            "feature_importance_weight": feature_importance_weight,
            "feature_importance_gain": feature_importance_gain,
            "feature_importance_cover": feature_importance_cover,
            "feature_importance_total_gain": feature_importance_total_gain,
            "feature_importance_total_cover": feature_importance_total_cover,
        },
        attrs={
            "description": "Inner state of the best XGBClassifier from RandomizedSearchCV.",
            "n_trees": n_trees,
            "objective": str(model.objective),
        },
    )
    return state


def extract_rf_feature_importance(
    model: RandomForestClassifier | RandomForestRegressor, training_data: TrainingSet
) -> xr.Dataset:
    """Extract feature importance from a trained RandomForest model as an xarray Dataset."""
    # Extract Random Forest-specific information
    # Note: cuML's RandomForestClassifier doesn't expose individual trees (estimators_)
    # like sklearn does, so we can only extract feature importances and model parameters

    # Feature importances (Gini importance)
    feature_importances = model.feature_importances_

    feature_importance = xr.DataArray(
        feature_importances,
        dims=["feature"],
        coords={"feature": training_data.feature_names},
        name="feature_importance",
        attrs={"description": "Gini importance (impurity-based feature importance)."},
    )

    # cuML RF doesn't expose individual trees, so we store model parameters instead
    n_estimators = model.n_estimators
    max_depth = model.max_depth

    # OOB score if available
    oob_score = None
    if hasattr(model, "oob_score_") and model.oob_score:
        oob_score = float(model.oob_score_)

    # cuML RandomForest doesn't provide per-tree statistics like sklearn
    # Store what we have: feature importances and model configuration
    attrs = {
        "description": "Inner state of the best RandomForestClassifier from RandomizedSearchCV (cuML).",
        "n_estimators": int(n_estimators),
        "note": "cuML RandomForest does not expose individual tree statistics like sklearn",
    }

    # Only add optional attributes if they have values
    if max_depth is not None:
        attrs["max_depth"] = int(max_depth)
    if oob_score is not None:
        attrs["oob_score"] = oob_score

    state = xr.Dataset(
        {
            "feature_importance": feature_importance,
        },
        attrs=attrs,
    )
    return state
