from pathlib import Path


def get_config_dir() -> Path:
    """Renvoie le dossier configs/ à la racine du dépôt (trois niveaux au-dessus de ce fichier)."""
    return Path(__file__).resolve().parent.parent.parent / "configs"
