"""Robot : recherche de sa balise dans l'image, puis calcul de sa position et de son orientation."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from reperage_robot_autonome.config_manager import ConstantsConfig
from reperage_robot_autonome.markers import get_markers
from reperage_robot_autonome.table import Table


@dataclass
class RobotPose:
    """Position et orientation du robot sur une image. Aucune valeur n'est arrondie.

    Les points en pixels sont dans le repère de l'image redressée. « compensé » : corrigé de la hauteur
    de la cible (voir camera_compensation).
    """
    x_mm: float                             # position dans le repère de la piste
    y_mm: float
    direction: float | None                 # degrés, entre 0 et 360. None si pas d'orientation calculable
    corners_px: np.ndarray                  # coins de la balise, non compensés, de forme (4, 2)
    center_px: tuple[float, float]          # centre de la balise, non compensé
    center_comp_px: tuple[float, float]     # centre compensé
    left_comp_px: tuple[float, float]       # milieu du bord gauche (coins 0 et 3), compensé
    right_comp_px: tuple[float, float]      # milieu du bord droit (coins 1 et 2), compensé


def find_robot(frame: np.ndarray, table: Table, detector: cv2.aruco.ArucoDetector, constants: ConstantsConfig, previous_pose: RobotPose | None) -> np.ndarray | None:
    """Cherche la balise du robot dans frame. Renvoie ses coins dans le repère de l'image redressée, ou None.

    Entre deux images le robot bouge peu : si sa position précédente est connue (previous_pose), seul un carré
    de robot_search_size_px pixels autour d'elle est redressé et analysé. S'il n'y est pas, la recherche est
    refaite sur toute l'image, avec la même frame : le robot n'est jamais vu en retard.
    """
    if previous_pose is not None:
        search_size = constants.robot_search_size_px
        # Coin haut-gauche du carré, gardé dans l'image redressée. Entier : les pixels sont les mêmes que dans l'image entière
        left, top = (
            max(0, min(round(center - search_size / 2), size - search_size))
            for center, size in zip(previous_pose.center_px, table.warp_size)
        )
        translation = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=np.float64)
        area = cv2.warpPerspective(frame, translation @ table.transform_matrix, (search_size, search_size))
        corners = get_markers(area, detector).get(constants.robot_id)
        if corners is not None:
            return corners + np.array([left, top], dtype=np.float32)

    img_wrapped = cv2.warpPerspective(frame, table.transform_matrix, table.warp_size)
    return get_markers(img_wrapped, detector).get(constants.robot_id)


def camera_compensation(x: float, y: float, table: Table) -> tuple[float, float]:
    """Corrige la position d'un point de l'image redressée pour la hauteur de la cible.

    La cible est posée en hauteur (robot.target_height_mm) : elle apparaît décalée par rapport à sa
    position au sol. La correction rapproche le point du point d'aplomb de la caméra d'une fraction
    hauteur de la cible / hauteur de la caméra, par un calcul de triangles semblables.

    Le calcul est exact pour une caméra sans distorsion : sa précision dépend de la position et de la hauteur
    de la caméra et de la hauteur de la cible, données dans calibration.yml.
    """
    camera_x, camera_y = table.camera_px
    x_cotangent = (camera_x - x) / table.camera_height_px
    y_cotangent = (camera_y - y) / table.camera_height_px
    return x + table.robot_target_height_px * x_cotangent, y + table.robot_target_height_px * y_cotangent


def compute_pose(corners: np.ndarray, table: Table) -> RobotPose:
    """Calcule la position (mm) et l'orientation (degrés) du robot à partir des coins de sa balise."""
    center_x, center_y = corners.mean(axis=0).tolist()
    center_comp_x, center_comp_y = camera_compensation(center_x, center_y, table)

    # Vecteur direction : du milieu du bord gauche (coins 0 et 3) vers le milieu du bord droit (coins 1 et 2)
    left_x, left_y = ((corners[0] + corners[3]) / 2).tolist()
    right_x, right_y = ((corners[1] + corners[2]) / 2).tolist()
    left_x, left_y = camera_compensation(left_x, left_y, table)
    right_x, right_y = camera_compensation(right_x, right_y, table)
    x_vect, y_vect = right_x - left_x, right_y - left_y
    # Repère image : Y vers le bas. Un vecteur nul n'a pas d'orientation
    direction = None if x_vect == 0 and y_vect == 0 else math.degrees(math.atan2(y_vect, x_vect)) % 360

    origin_x, origin_y = table.origin_px
    return RobotPose(
        x_mm=table.mm_per_px * (center_comp_x - origin_x),
        y_mm=table.mm_per_px * (center_comp_y - origin_y),
        direction=direction,
        corners_px=corners,
        center_px=(center_x, center_y),
        center_comp_px=(center_comp_x, center_comp_y),
        left_comp_px=(left_x, left_y),
        right_comp_px=(right_x, right_y),
    )
