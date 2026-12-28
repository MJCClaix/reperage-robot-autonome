"""Détection des balises ArUco dans une image.

Les coins d'une balise sont un tableau float32 de forme (4, 2), en pixels, dans l'ordre donné par OpenCV.
"""
import cv2
import numpy as np


def create_detector() -> cv2.aruco.ArucoDetector:
    """Crée le détecteur de balises (dictionnaire DICT_4X4_50), à réutiliser pour toutes les images."""
    parameters = cv2.aruco.DetectorParameters()
    # Coins des balises affinés sous le pixel (par défaut, OpenCV ne les affine pas) : position et angle plus précis
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), parameters)


def get_markers(img: np.ndarray, detector: cv2.aruco.ArucoDetector) -> dict[int, np.ndarray]:
    """Détecte les balises présentes dans img. Renvoie {id de balise : coins}, vide si aucune balise n'est trouvée.

    Si un même identifiant est vu plusieurs fois, la dernière balise détectée est gardée.
    """
    bboxes, ids, _ = detector.detectMarkers(img)
    # ids peut être de forme (N, 1) ou (N,) selon la version d'OpenCV : on l'aplatit. Chaque bbox est de forme (1, 4, 2)
    return {int(marker_id): bbox[0] for bbox, marker_id in zip(bboxes, ids.ravel())}
