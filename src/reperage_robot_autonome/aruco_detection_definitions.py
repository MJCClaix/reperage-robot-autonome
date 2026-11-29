# -*- coding: utf-8 -*-
"""
Fonctions de détection, de transformation et de dessin pour les balises ArUco.

Les dimensions de l'image redressée sont lues dans la section calibration de configs.yml
(passée à four_point_transform).
"""
# %%
import cv2
import numpy as np
import time
from reperage_robot_autonome.config_manager import CalibrationConfig


# ─── Coins et centres des balises ───

def get_marker_coordinates(markers, ids, point=0):
    """Renvoie les coordonnées entières (x, y) d'un coin de chaque balise.

    Paramètres :
        markers : coins renvoyés par cv2.aruco, un tableau (1, 4, 2) par balise.
        ids : identifiants des balises, renvoyés tels quels (non utilisés).
        point : index du coin (0 à 3), dans l'ordre donné par OpenCV.

    Retour : (liste de [x, y], ids).
    """
    marker_array = []
    for marker in markers:
        marker_array.append([int(marker[0][point][0]), int(marker[0][point][1])])

    return marker_array, ids


def get_marker_center_foam(marker):
    """Renvoie le centre d'une balise, moyenne de ses 4 coins.

    « foam » désigne la cible posée sur le robot.

    Paramètre : marker, liste contenant une seule balise.
    Retour : [[x, y]] en entiers, ou [[0, 0]] si la liste est vide.
    """
    left_top, ids = get_marker_coordinates(marker, 1, point=0)
    right_top, ids = get_marker_coordinates(marker, 1, point=1)
    left_bot, ids = get_marker_coordinates(marker, 1, point=2)
    right_bot, ids = get_marker_coordinates(marker, 1, point=3)
    if bool(left_top):
        center_x = (left_top[0][0] + right_top[0][0] + left_bot[0][0] + right_bot[0][0]) * 0.25
        center_y = (left_top[0][1] + right_top[0][1] + left_bot[0][1] + right_bot[0][1]) * 0.25
        marker_center = [[int(center_x), int(center_y)]]
    else:
        marker_center = [[0, 0]]
    return marker_center


# ─── Dessin ───

def draw_corners(img, corners):
    """Dessine un disque vert de rayon 10 px sur chaque point de corners."""
    for corner in corners:
        cv2.circle(img, (corner[0], corner[1]), 10, (0, 255, 0), thickness=-1)


def draw_numbers(img, corners, ids):
    """Écrit l'identifiant ids[i] à côté du point corners[i]."""
    number = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 4
    for corner in corners:
        cv2.putText(img, str(ids[number]), (corner[0] + 10, corner[1] + 10), font, 2, (0, 0, 0), thickness)
        number = number + 1


def show_spec(img, corners):
    """Affiche en haut à gauche le nombre de balises trouvées."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    amount_of_corners = len(corners)
    spec_string = str(amount_of_corners) + " markers found."
    cv2.putText(img, spec_string, (15, 15), font, 0.5, (0, 0, 250), thickness)


def draw_field(img, corners, ids):
    """Colore en semi-transparent le quadrilatère formé par les balises 1 à 4.

    Ne fait rien si on n'a pas exactement 4 coins. Lève ValueError si l'un des
    identifiants 1 à 4 manque dans ids.

    Retour : (image, square_found).
    """
    if len(corners) == 4:
        # Range les coins dans l'ordre des identifiants 1, 2, 3, 4
        markers_sorted = [0, 0, 0, 0]
        for sorted_corner_id in [1, 2, 3, 4]:
            index = ids.index(sorted_corner_id)
            markers_sorted[sorted_corner_id - 1] = corners[index]

        contours = np.array(markers_sorted)
        overlay = img.copy()
        cv2.fillPoly(overlay, pts=[contours], color=(255, 215, 0))
        alpha = 0.4  # opacité du remplissage
        img_new = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
        square_found = True
    else:
        img_new = img
        square_found = False
    return img_new, square_found


# ─── Transformation de perspective ───

def order_points(pts):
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


def four_point_transform(image, pts, calibration: CalibrationConfig):
    """Redresse l'image vue depuis les 4 points de pts (les balises de la table).

    Les dimensions viennent de la section calibration de configs.yml :
    - margins.side_px : marge latérale (border_size) ;
    - margins.top_px : marge au-dessus des balises du haut (border_size_vert) ;
    - margins.bottom_px : marge sous les balises du bas (border_size_bottom) ;
    - track.width_px : largeur entre les balises du bas (max_width) ;
    - track.real_height_mm / track.real_width_mm : proportion qui donne max_height.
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
    warped = cv2.warpPerspective(image, transform_matrix, (max_width + 2 * margins.side_px, max_height + margins.top_px + margins.bottom_px))
    return warped
