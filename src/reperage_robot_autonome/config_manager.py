from pathlib import Path

import yaml
from pydantic import BaseModel


class RedisConfig(BaseModel):
    host: str
    port: int
    db: int


class MarginsConfig(BaseModel):
    side_px: int
    top_px: int
    bottom_px: int


class TrackConfig(BaseModel):
    width_px: int
    real_width_mm: float
    real_height_mm: float


class CameraConfig(BaseModel):
    height_mm: float


class RobotConfig(BaseModel):
    target_height_mm: float


class CalibrationConfig(BaseModel):
    margins: MarginsConfig
    track: TrackConfig
    camera: CameraConfig
    robot: RobotConfig


class Config(BaseModel):
    redis: RedisConfig
    calibration: CalibrationConfig

    @classmethod
    def load_from_yml(cls, yml_file: Path) -> Config:
        with open(yml_file) as f:
            return cls(**yaml.safe_load(f))