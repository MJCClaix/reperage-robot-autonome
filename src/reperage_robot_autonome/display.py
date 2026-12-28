"""Affichage OpenCV : fenêtres et dessins de debug.

cv2 attend des pixels entiers : les arrondis de ce fichier ne servent qu'à l'affichage.
"""
import cv2
import numpy as np
from screeninfo import ScreenInfoError, get_monitors

from reperage_robot_autonome.config_manager import Config
from reperage_robot_autonome.robot import RobotPose
from reperage_robot_autonome.table import Table

# Options d'affichage des fenêtres OpenCV
WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ─── Fenêtres ───

def open_window() -> bool:
    """Ouvre la fenêtre img_wrapped à la taille de l'écran principal. Renvoie False si aucun écran n'est détecté."""
    try:
        monitors = get_monitors()
    except ScreenInfoError:
        monitors = []
    if not monitors:
        print("Aucun écran détecté : passage en mode headless, rien ne sera affiché.")
        return False

    monitor = next((m for m in monitors if m.is_primary), monitors[0])
    cv2.namedWindow("img_wrapped", WINDOW_FLAGS)
    cv2.resizeWindow("img_wrapped", monitor.width, monitor.height)
    return True


def imshow(name: str, image: np.ndarray) -> None:
    """Affiche image dans la fenêtre name, en recréant la fenêtre si elle a été fermée.

    L'image est d'abord réduite à la taille de la fenêtre : cv2.resize est bien plus rapide
    que la réduction faite par Windows au moment de repeindre la fenêtre.
    """
    if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
        cv2.namedWindow(name, WINDOW_FLAGS)

    height, width = image.shape[:2]
    _, _, window_width, window_height = cv2.getWindowImageRect(name)
    scale = min(window_width / width, window_height / height)
    # Taille nulle ou négative : fenêtre réduite ou pas encore dessinée, l'image est donnée telle quelle
    if 0 < scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_LINEAR)

    cv2.imshow(name, image)


def show_frame(frame: np.ndarray, table: Table, pose: RobotPose | None, config: Config, fps: float) -> bool:
    """Dessine et affiche l'image redressée et l'image de la caméra. Renvoie False si la touche q est pressée.

    Modifie frame : à appeler après la recherche du robot.
    """
    img_wrapped = cv2.warpPerspective(frame, table.transform_matrix, table.warp_size)
    if pose is not None:
        draw_robot(img_wrapped, pose, table, config.constants.robot_id)
    draw_axes(img_wrapped, table, config)
    cv2.putText(img_wrapped, f"{fps:.1f} FPS", (10, 100), FONT, 1, (255, 255, 255), 2)
    draw_table(frame, table)

    imshow("img_wrapped", img_wrapped)
    imshow("frame_with_square", frame)
    # pollKey à chaque frame : c'est lui qui repeint les fenêtres. Appelé moins souvent, l'affichage
    # saute des images et les FPS écrits à l'écran ne correspondent plus à ce qu'on voit.
    # Masque 0xFF pour les plateformes qui renvoient plus d'un octet
    return (cv2.pollKey() & 0xFF) != ord("q")


# ─── Dessins ───

def draw_numbers(img: np.ndarray, points: np.ndarray, numbers: list[int]) -> None:
    """Écrit numbers[i] à côté du point points[i]."""
    for (x, y), number in zip(points, numbers):
        cv2.putText(img, str(number), (int(x) + 10, int(y) + 10), FONT, 2, (0, 0, 0), 4)


def draw_table(frame: np.ndarray, table: Table) -> None:
    """Numérote les coins de la table (1 à 4) et colore son quadrilatère en semi-transparent, dans l'image de la caméra."""
    draw_numbers(frame, table.corners_frame_px, [1, 2, 3, 4])

    contours = table.corners_frame_px.astype(np.int32)
    # Travail seulement dans le rectangle englobant le quadrilatère (plus rapide)
    x, y, w, h = cv2.boundingRect(contours)
    region = frame[y:y + h, x:x + w]
    overlay = region.copy()
    cv2.fillPoly(overlay, pts=[contours - [x, y]], color=(255, 215, 0))
    alpha = 0.4  # opacité du remplissage
    frame[y:y + h, x:x + w] = cv2.addWeighted(overlay, alpha, region, 1 - alpha, 0)


def draw_robot(img: np.ndarray, pose: RobotPose, table: Table, robot_id: int) -> None:
    """Dessine sur l'image redressée la position et la direction du robot, et les numéros des balises."""
    height, width = img.shape[:2]
    x, y = int(pose.center_px[0]), int(pose.center_px[1])
    x_comp, y_comp = int(pose.center_comp_px[0]), int(pose.center_comp_px[1])
    left = int(pose.left_comp_px[0]), int(pose.left_comp_px[1])
    right = int(pose.right_comp_px[0]), int(pose.right_comp_px[1])

    # Disque vert et croix rouge sur le centre du robot, avant compensation
    cv2.circle(img, (x, y), 10, (0, 255, 0), thickness=-1)
    cv2.line(img, (x, 0), (x, height), (0, 0, 255), 2)
    cv2.line(img, (0, y), (width, y), (0, 0, 255), 2)
    # Vecteurs vers les bords gauche (bleu) et droit (magenta) de la balise, tracés depuis l'origine de l'image
    cv2.line(img, (0, 0), left, (255, 0, 0), 2)
    cv2.line(img, (0, 0), right, (255, 0, 255), 2)
    draw_numbers(img, np.vstack([pose.corners_px[:1], table.corners_px]), [robot_id, *table.marker_ids])
    # Croix verte sur le centre du robot, après compensation
    cv2.line(img, (x_comp, 0), (x_comp, height), (0, 255, 0), 2)
    cv2.line(img, (0, y_comp), (width, y_comp), (0, 255, 0), 2)
    # Vecteur direction après compensation, copié en (100, 100) pour lecture
    x_vect = pose.right_comp_px[0] - pose.left_comp_px[0]
    y_vect = pose.right_comp_px[1] - pose.left_comp_px[1]
    cv2.line(img, left, right, (255, 0, 0), 2)
    cv2.line(img, (100, 100), (100 + int(x_vect), 100 + int(y_vect)), (255, 0, 255), 2)

    # Coordonnées (mm) et direction (degrés)
    cv2.putText(img, f"{pose.x_mm:.0f}", (10, 40), FONT, 1, (0, 255, 0), 2)
    cv2.putText(img, f"{pose.y_mm:.0f}", (130, 40), FONT, 1, (0, 255, 0), 2)
    cv2.putText(img, "-" if pose.direction is None else f"{pose.direction:.0f}", (10, 70), FONT, 1, (0, 255, 255), 2)


def draw_axes(img: np.ndarray, table: Table, config: Config) -> None:
    """Dessine sur l'image redressée les axes de la piste, leurs noms et la cible."""
    ox, oy = int(table.origin_px[0]), int(table.origin_px[1])
    axis_length = config.constants.axis_length_px
    cv2.line(img, (ox, oy), (ox + axis_length, oy), (255, 0, 0), 2)
    cv2.line(img, (ox, oy), (ox, oy + axis_length), (255, 0, 0), 2)
    # Cercle bleu à la cible. Conversion mm -> px, inverse de celle des coordonnées envoyées
    target = config.calibration.target_position_mm
    target_px = (ox + int(target.x / table.mm_per_px), oy + int(target.y / table.mm_per_px))
    cv2.circle(img, target_px, radius=5, color=(255, 0, 0), thickness=-1)
    # Noms des axes X, Y et de l'origine 0, placés par rapport à l'origine
    cv2.putText(img, "X", (ox + 123, oy - 33), FONT, 1, (255, 0, 0), 2)
    cv2.putText(img, "Y", (ox - 134, oy + 194), FONT, 1, (255, 0, 0), 2)
    cv2.putText(img, "0", (ox - 97, oy - 6), FONT, 1, (255, 0, 0), 2)
