"""Table (piste) : détection de ses 4 balises fixes et géométrie de l'image redressée.

Tout est calculé une seule fois au démarrage, car les balises et la caméra ne bougent pas.
"""
import time
from dataclasses import dataclass

import cv2
import numpy as np

from reperage_robot_autonome.config_manager import CalibrationConfig, Config
from reperage_robot_autonome.markers import get_markers

# Durée maximale (secondes) d'attente d'une image où les 4 balises de la table sont visibles, au démarrage
TABLE_MARKERS_TIMEOUT = 15.0


@dataclass
class Table:
    """Géométrie de la table, calculée une fois par build_table.

    Sauf mention contraire, les longueurs et les points en pixels sont dans le repère de l'image redressée.
    """
    transform_matrix: np.ndarray            # image de la caméra -> image redressée
    warp_size: tuple[int, int]              # (largeur, hauteur) de l'image redressée
    mm_per_px: float
    origin_px: tuple[float, float]          # coin haut-gauche de la piste
    camera_px: tuple[float, float]          # point d'aplomb de la caméra
    camera_height_px: float
    robot_target_height_px: float           # hauteur de la cible ArUco posée sur le robot
    marker_ids: list[int]                   # IDs des balises de la table, dans l'ordre des coins 1 à 4
    corners_frame_px: np.ndarray            # coins 1 à 4 dans l'image de la caméra, de forme (4, 2)
    corners_px: np.ndarray                  # les mêmes coins dans l'image redressée


def find_table_markers(cap: cv2.VideoCapture, detector: cv2.aruco.ArucoDetector, table_ids: dict[int, int], timeout: float = TABLE_MARKERS_TIMEOUT) -> dict[int, np.ndarray]:
    """Lit la caméra jusqu'à une image où toutes les balises de la table sont visibles. Renvoie {id de balise : coins}.

    Les premières images d'une caméra ne sont pas toujours exploitables : softcam (simulateur) livre une image
    noire tant que le simulateur n'a pas envoyé la sienne, et une vraie caméra règle encore son exposition.
    Les 4 balises doivent être vues sur la même image, pour que leurs positions soient cohérentes.

    Lève RuntimeError si cela n'arrive pas avant timeout secondes.
    """
    deadline = time.perf_counter() + timeout
    frame_count = 0
    missing_ids = sorted(table_ids)
    while time.perf_counter() < deadline:
        ret, frame = cap.read()
        if not ret:
            # Pas encore d'image : courte pause pour ne pas occuper le processeur
            time.sleep(0.05)
            continue
        frame_count += 1
        table_markers = {marker_id: corners for marker_id, corners in get_markers(frame, detector).items() if marker_id in table_ids}
        missing_ids = sorted(set(table_ids) - set(table_markers))
        if not missing_ids:
            return table_markers
        if frame_count == 1:
            print(f"Balises de table non vues sur la première image (IDs {missing_ids}) : nouvel essai pendant {timeout:.0f} s au plus.")

    if frame_count == 0:
        raise RuntimeError(f"Aucune image reçue de la caméra en {timeout:.0f} s")
    raise RuntimeError(f"Balises de table non vues en {timeout:.0f} s ({frame_count} images) : IDs {missing_ids} absents de la dernière image")


def order_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points en haut-gauche, haut-droit, bas-droit, bas-gauche.

    Repère image (y vers le bas) : haut-gauche a la somme x + y minimale,
    bas-droit la somme maximale, haut-droit la différence y - x minimale,
    bas-gauche la différence maximale.

    Retour : tableau float32 de forme (4, 2).
    """
    rect = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def find_origin_px(table_markers: dict[int, np.ndarray], transform_matrix: np.ndarray, calibration: CalibrationConfig, mm_per_px: float) -> tuple[float, float]:
    """Origine de la piste (coin haut-gauche) dans l'image redressée, en pixels.

    Les coins des balises de la table sont projetés dans l'image redressée. La taille d'une balise
    se mesure sur ses côtés (moyenne des 4 côtés de chaque balise), sa demi-taille sert de décalage.
    Le point de référence d'une balise est son coin 0 (celui du quadrilatère). Il s'agit du coin
    inférieur droit : le centre de la balise est donc à -demi-balise en x et en y de ce point.
    Origine = centre de la balise de référence - sa position dans le repère de la piste (mm, converti en px).
    """
    warped_corners = {
        marker_id: cv2.perspectiveTransform(corners.reshape(-1, 1, 2), transform_matrix).reshape(-1, 2)
        for marker_id, corners in table_markers.items()
    }
    side_px = float(np.mean([np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).mean() for corners in warped_corners.values()]))
    half_side_px = side_px / 2
    ref_x, ref_y = warped_corners[calibration.origin_tag.id][0]
    position = calibration.origin_tag.position_mm
    return (
        float(ref_x) - half_side_px - position.x / mm_per_px,
        float(ref_y) - half_side_px - position.y / mm_per_px,
    )


def build_table(table_markers: dict[int, np.ndarray], config: Config) -> Table:
    """Calcule la géométrie de la table à partir de ses balises et de calibration.yml.

    L'image redressée contient le rectangle des 4 balises (track.width_px de large, hauteur donnée par
    la proportion track.real_height_mm / track.real_width_mm), entouré des marges de la section margins.
    """
    calibration = config.calibration
    margins = calibration.margins
    track = calibration.track

    # Coin 0 de chaque balise, dans l'ordre des coins 1 à 4 de la table
    marker_ids = sorted(config.constants.table_ids, key=config.constants.table_ids.__getitem__)
    corners_frame_px = np.array([table_markers[marker_id][0] for marker_id in marker_ids])

    # Redressement : le quadrilatère des 4 balises est projeté sur un rectangle
    left, top = margins.side_px, margins.top_px
    right = left + track.width_px
    bottom = top + int(track.width_px * track.real_height_mm / track.real_width_mm)
    rectangle = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype="float32")
    transform_matrix = cv2.getPerspectiveTransform(order_points(corners_frame_px), rectangle)

    mm_per_px = track.real_width_mm / track.width_px
    origin_x, origin_y = find_origin_px(table_markers, transform_matrix, calibration, mm_per_px)
    camera = calibration.camera

    return Table(
        transform_matrix=transform_matrix,
        warp_size=(right + margins.side_px, bottom + margins.bottom_px),
        mm_per_px=mm_per_px,
        origin_px=(origin_x, origin_y),
        # Du repère de la piste (mm) à celui de l'image redressée (px), avec la même origine que le robot
        camera_px=(origin_x + camera.position_mm.x / mm_per_px, origin_y + camera.position_mm.y / mm_per_px),
        camera_height_px=camera.height_mm / mm_per_px,
        robot_target_height_px=calibration.robot.target_height_mm / mm_per_px,
        marker_ids=marker_ids,
        corners_frame_px=corners_frame_px,
        corners_px=cv2.perspectiveTransform(corners_frame_px.reshape(-1, 1, 2), transform_matrix).reshape(-1, 2),
    )
