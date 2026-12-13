"""
Fonctions de détection, de transformation et de dessin pour les balises ArUco.

Les dimensions de l'image redressée sont lues dans la section calibration de calibration.yml
(passée à build_perspective).
"""
import cv2
import numpy as np
from collections.abc import Sequence
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass
from reperage_robot_autonome.config_manager import CalibrationConfig


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class ArucoMarker:
    """Balise ArUco détectée : son identifiant et ses coins.

    bbox : coins renvoyés par cv2.aruco, de forme (1, 4, 2).
    """
    id: int
    bbox: np.ndarray


# ─── Coins et centres des balises ───

def get_marker_coordinates(markers: list[ArucoMarker], point: int = 0) -> list[tuple[float, float]]:
    """Renvoie les coordonnées (x, y) en pixels d'un coin de chaque balise, sans arrondi.

    Paramètres :
        markers : balises détectées.
        point : index du coin (0 à 3), dans l'ordre donné par OpenCV.

    Retour : liste de (x, y), un par balise.
    """
    return [(float(marker.bbox[0][point][0]), float(marker.bbox[0][point][1])) for marker in markers]


def get_marker_center_foam(marker: ArucoMarker) -> tuple[float, float]:
    """Renvoie le centre d'une balise : moyenne de ses 4 coins, sans arrondi.

    « foam » désigne la cible posée sur le robot.
    """
    center_x, center_y = marker.bbox[0].mean(axis=0).tolist()
    return center_x, center_y


# ─── Dessin (affichage uniquement : cv2 attend des entiers en pixels) ───

def draw_corners(img: np.ndarray, corners: Sequence[tuple[float, float]]) -> None:
    """Dessine un disque vert de rayon 10 px sur chaque point de corners (debug)."""
    for x, y in corners:
        cv2.circle(img, (int(x), int(y)), 10, (0, 255, 0), thickness=-1)


def draw_numbers(img: np.ndarray, corners: Sequence[tuple[float, float]], ids: Sequence[int]) -> None:
    """Écrit l'identifiant ids[i] à côté du point corners[i] (debug)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 4
    for corner, marker_id in zip(corners, ids):
        cv2.putText(img, str(marker_id), (int(corner[0]) + 10, int(corner[1]) + 10), font, 2, (0, 0, 0), thickness)


def show_spec(img: np.ndarray, corners: Sequence[tuple[float, float]]) -> None:
    """Affiche en haut à gauche le nombre de balises trouvées (debug)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    spec_string = f"{len(corners)} markers found."
    cv2.putText(img, spec_string, (15, 15), font, 0.5, (0, 0, 250), thickness)


def draw_field(img: np.ndarray, corners: Sequence[tuple[float, float]], ids: Sequence[int]) -> tuple[np.ndarray, bool]:
    """Colore en semi-transparent le quadrilatère formé par les balises 1 à 4.

    Modifie img en place, et seulement dans le rectangle englobant le quadrilatère (plus rapide).
    Ne fait rien si on n'a pas exactement 4 coins. Lève ValueError si l'un des
    identifiants 1 à 4 manque dans ids.

    Retour : (image, square_found).
    """
    if len(corners) == 4:
        # Range les coins dans l'ordre des identifiants 1, 2, 3, 4
        markers_sorted: list[tuple[float, float]] = [(0.0, 0.0)] * 4
        for sorted_corner_id in [1, 2, 3, 4]:
            index = ids.index(sorted_corner_id)
            markers_sorted[sorted_corner_id - 1] = corners[index]

        # fillPoly attend des entiers : arrondi uniquement pour l'affichage
        contours = np.array(markers_sorted, dtype=np.int32)
        # Travail seulement dans le rectangle englobant le quadrilatère
        x, y, w, h = cv2.boundingRect(contours)
        region = img[y:y + h, x:x + w]
        overlay = region.copy()
        cv2.fillPoly(overlay, pts=[contours - [x, y]], color=(255, 215, 0))
        alpha = 0.4  # opacité du remplissage
        img[y:y + h, x:x + w] = cv2.addWeighted(overlay, alpha, region, 1 - alpha, 0)
        square_found = True
    else:
        square_found = False
    return img, square_found


# ─── Transformation de perspective ───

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


def build_perspective(pts: np.ndarray, calibration: CalibrationConfig) -> tuple[np.ndarray, tuple[int, int]]:
    """Calcule une seule fois la matrice de redressement à partir des 4 points de pts (les balises de la table).

    Les dimensions viennent de la section calibration de calibration.yml :
    - margins.side_px : marge latérale, à gauche et à droite de la piste ;
    - margins.top_px : marge au-dessus des balises du haut ;
    - margins.bottom_px : marge sous les balises du bas ;
    - track.width_px : largeur entre les balises du bas ;
    - track.real_height_mm / track.real_width_mm : proportion qui donne la hauteur de la piste.

    Retour : (matrice, (largeur, hauteur)) de l'image redressée, à passer à apply_perspective.
    Taille de sortie : (max_width + 2 * side_px) x (max_height + top_px + bottom_px).
    """
    margins = calibration.margins
    track = calibration.track
    max_width = track.width_px
    max_height = int(track.width_px * track.real_height_mm / track.real_width_mm)

    rect = order_points(pts)
    dst = np.array([
        [margins.side_px, margins.top_px],
        [max_width + margins.side_px, margins.top_px],
        [max_width + margins.side_px, max_height + margins.top_px],
        [margins.side_px, max_height + margins.top_px]], dtype="float32")
    transform_matrix = cv2.getPerspectiveTransform(rect, dst)
    output_size = (max_width + 2 * margins.side_px, max_height + margins.top_px + margins.bottom_px)
    return transform_matrix, output_size


def apply_perspective(image: np.ndarray, transform_matrix: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    """Redresse image avec la matrice calculée par build_perspective. Appelée à chaque frame."""
    return cv2.warpPerspective(image, transform_matrix, output_size)
