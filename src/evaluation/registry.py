"""MLflow registry helpers shared by the register, train and promote scripts."""
import mlflow
from mlflow import MlflowClient

from src.sentiment.types import LABELS

REGISTERED_NAME = "finbert-sentiment"


def alias_version(client: MlflowClient, alias: str, name: str = REGISTERED_NAME) -> str | None:
    """Version number behind an alias, or None when the alias (or the model) doesn't exist."""
    if not client.search_registered_models(filter_string=f"name = '{name}'"):
        return None
    version = client.get_registered_model(name).aliases.get(alias)
    return str(version) if version is not None else None


def log_and_register(model, tokenizer, name: str = REGISTERED_NAME) -> str:
    """Log the model to the active run and register it. Returns the new version number. Moves no alias."""
    import mlflow.transformers
    import torch
    import transformers

    order = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    if order != LABELS:   # the API maps outputs by position, so another order would swap labels silently
        raise ValueError(f"model labels {order} must be exactly {LABELS}")
    info = mlflow.transformers.log_model(
        transformers_model={"model": model, "tokenizer": tokenizer},
        name="model",
        task="text-classification",
        registered_model_name=name,
        # MLflow otherwise adds torchvision to a torch model's requirements and fails without it.
        pip_requirements=[f"transformers=={transformers.__version__}", f"torch=={torch.__version__}"],
    )
    return str(info.registered_model_version)
