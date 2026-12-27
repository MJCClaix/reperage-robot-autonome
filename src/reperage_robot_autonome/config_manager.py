"""Modèles de configuration, chargés depuis le dossier configs/ (voir paths.py).

Trois fichiers YAML :
  - configs.yml : Redis et caméra ;
  - calibration.yml : dimensions et positions de la piste (mm et pixels) ;
  - constants.yml : autres constantes (identifiants de balises, affichage).
"""
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class RedisConfig(BaseModel):
    """Connexion au serveur Redis (section redis de configs.yml)."""
    host: str
    port: int
    db: int


class CameraConfig(BaseModel):
    """Caméra (section camera de configs.yml) : index et résolution demandée."""
    index: int
    width_px: int
    height_px: int


class MarginsConfig(BaseModel):
    """Marges autour de la piste, dans l'image redressée (pixels)."""
    side_px: int
    top_px: int
    bottom_px: int


class FieldConfig(BaseModel):
    """Piste (tapis) : dimensions réelles en mm."""
    real_width_mm: float
    real_height_mm: float


class TrackConfig(BaseModel):
    """Piste : largeur en pixels de l'image redressée et dimensions réelles en mm."""
    width_px: int
    real_width_mm: float
    real_height_mm: float


class CalibrationCameraConfig(BaseModel):
    """Caméra dans calibration.yml : hauteur au-dessus de la table."""
    height_mm: float


class RobotConfig(BaseModel):
    """Robot : hauteur de la cible ArUco posée dessus."""
    target_height_mm: float


class PointConfig(BaseModel):
    """Point en pixels (origine, marges de référence) ou en mm (cible)."""
    x: int
    y: int


class OriginTagConfig(BaseModel):
    """Balise qui définit l'origine de la piste (coin haut-gauche) : son identifiant et son centre en mm."""
    id: int
    position_mm: PointConfig


class CameraOffsetConfig(BaseModel):
    """Décalage du point d'aplomb de la caméra, en mm, par rapport aux bords de la piste.

    y_parts sont ajoutés l'un à l'autre pour donner le décalage en Y.
    """
    x: float
    y_parts: list[float]


class CalibrationConfig(BaseModel):
    """Section calibration de calibration.yml."""
    margins: MarginsConfig
    field: FieldConfig
    track: TrackConfig
    camera: CalibrationCameraConfig
    robot: RobotConfig
    origin_tag: OriginTagConfig
    camera_offset_mm: CameraOffsetConfig
    target_position_mm: PointConfig


class ConstantsConfig(BaseModel):
    """Constantes du programme (constants.yml)."""
    robot_id: int
    table_ids: dict[int, int]
    target_direction: int
    axis_length_px: int
    robot_search_size_px: int = Field(gt=0)


def _read_yaml(path: Path) -> dict[str, Any]:
    """Lit un fichier YAML en UTF-8 et renvoie son contenu sous forme de dictionnaire."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class Config(BaseModel):
    """Ensemble de la configuration, regroupant les trois fichiers."""
    redis: RedisConfig
    camera: CameraConfig
    calibration: CalibrationConfig
    constants: ConstantsConfig

    @classmethod
    def load(cls, config_dir: Path) -> "Config":
        """Charge configs.yml, calibration.yml et constants.yml depuis config_dir."""
        general = _read_yaml(config_dir / "configs.yml")
        return cls(
            redis=general["redis"],
            camera=general["camera"],
            calibration=_read_yaml(config_dir / "calibration.yml")["calibration"],
            constants=ConstantsConfig.model_validate(_read_yaml(config_dir / "constants.yml")),
        )
