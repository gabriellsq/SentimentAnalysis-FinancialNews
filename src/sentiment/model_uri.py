"""Torch-free helpers for MLflow model URIs."""


def parse_alias_uri(uri: str) -> tuple[str, str] | None:
    """models:/name@alias -> (name, alias); any other URI -> None."""
    path = uri.removeprefix("models:/")
    if path == uri or "@" not in path:
        return None
    name, alias = path.split("@", 1)
    return name, alias
