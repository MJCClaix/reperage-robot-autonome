"""
Suivi du robot sur la piste à partir de balises ArUco.

Au démarrage, le programme repère une seule fois les 4 balises fixes de la table (IDs 20 à 23),
sur la première image. Ensuite, pour chaque image de la caméra, il :
  1. redresse l'image pour obtenir une vue de dessus de la piste ;
  2. repère le robot (balise robot_id, voir constants.yml) et calcule sa position (mm) et son orientation (degrés) ;
  3. écrit ces valeurs dans Redis.

Repère de la piste (après redressement) : origine au coin haut-gauche de la piste,
X vers la droite, Y vers le bas. Les coordonnées sont en mm.

Lancer ce fichier depuis la racine du projet :
    uv run python src/reperage_robot_autonome/aruco_detection.py
Les modules du projet sont importés par leur nom simple (from aruco_detection_definitions import *) :
cela ne marche que si src/reperage_robot_autonome/ est dans sys.path, donc en lançant ce fichier directement.

Options en ligne de commande : --debug (prints de debug) et --headless (pas d'affichage OpenCV).
Les dessins de debug sont toujours faits.
Les valeurs dérivées de la calibration sont calculées une fois dans main() (build_geometry).
"""
import argparse
import atexit
import csv
import math
import time
from pathlib import Path

from aruco_detection_definitions import *
import numpy as np
from pydantic.dataclasses import dataclass
from screeninfo import ScreenInfoError, get_monitors

from reperage_robot_autonome.config_manager import CalibrationConfig, Config
from reperage_robot_autonome.network import RedisClient
from reperage_robot_autonome.paths import get_config_dir

# Options d'affichage des fenêtres OpenCV
WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
# Fichier CSV du profiling (temps par étape et par frame), écrit à la fin du programme
PROFILING_PATH = Path("profiling.csv")


@dataclass
class Geometry:
    """Grandeurs géométriques dérivées de calibration.yml, calculées une fois dans main().

    Les longueurs en pixels sont dans le repère de l'image redressée.
    """
    mm_per_px: float
    max_height: int
    offset_x: int
    offset_y: int
    origin_x: int
    origin_y: int
    camera_x_px: float
    camera_y_px: float
    h_foam_px: float
    h_camera_px: float


def build_geometry(calibration: CalibrationConfig) -> Geometry:
    """Calcule les grandeurs géométriques à partir de la section calibration."""
    # mm par pixel (1800 mm / 800 px avec calibration.yml)
    mm_per_px = calibration.track.real_width_mm / calibration.track.width_px
    # Hauteur de l'image redressée entre les balises du bas et du haut (pixels)
    max_height = int(calibration.track.width_px * calibration.track.real_height_mm / calibration.track.real_width_mm)
    # Origine de la piste : origin_px est mesurée pour les marges de référence (reference_margins_px).
    # On la décale quand les marges changent, pour que les coordonnées en mm restent les mêmes.
    offset_x = calibration.margins.side_px - calibration.reference_margins_px.x
    offset_y = calibration.margins.top_px - calibration.reference_margins_px.y
    # Point d'aplomb de la caméra dans le repère de l'image redressée (décalages de camera_offset_mm)
    camera_x_px = calibration.camera_offset_mm.x / mm_per_px + calibration.track.width_px / 2 + calibration.margins.side_px
    camera_y_px = sum(part / mm_per_px for part in calibration.camera_offset_mm.y_parts) + max_height + calibration.margins.top_px
    return Geometry(
        mm_per_px=mm_per_px,
        max_height=max_height,
        offset_x=offset_x,
        offset_y=offset_y,
        origin_x=calibration.origin_px.x + offset_x,
        origin_y=calibration.origin_px.y + offset_y,
        camera_x_px=camera_x_px,
        camera_y_px=camera_y_px,
        # Hauteurs de la cible et de la caméra converties de mm en pixels
        h_foam_px=calibration.robot.target_height_mm / mm_per_px,
        h_camera_px=calibration.camera.height_mm / mm_per_px,
    )


def get_markers(img: np.ndarray, detector: cv2.aruco.ArucoDetector) -> list[ArucoMarker]:
    """Détecte les balises ArUco présentes dans img avec le détecteur donné.

    Retour : une ArucoMarker par balise (identifiant et coins). Liste vide si aucune balise n'est trouvée.
    """
    bboxes, ids, _ = detector.detectMarkers(img)
    # ids peut être de forme (N, 1) ou (N,) selon la version d'OpenCV : on l'aplatit
    return [ArucoMarker(id=int(marker_id), bbox=bbox) for bbox, marker_id in zip(bboxes, ids.ravel())]


def find_table_square(frame: np.ndarray, detector: cv2.aruco.ArucoDetector, table_ids: dict[int, int]) -> list[tuple[float, float]]:
    """Repère les coins de la table sur une image et renvoie les 4 coins, dans l'ordre des coins 1 à 4.

    Lève RuntimeError si une des balises de table n'est pas visible sur cette image.
    """
    markers = get_markers(frame, detector)
    table_corners: dict[int, tuple[float, float]] = {}
    for marker, corner in zip(markers, get_marker_coordinates(markers, 0)):
        if marker.id in table_ids:
            table_corners[table_ids[marker.id]] = corner
    missing_ids = [marker_id for marker_id, coin in table_ids.items() if coin not in table_corners]
    if missing_ids:
        raise RuntimeError(f"Balises de table non vues sur la première image : IDs {sorted(missing_ids)}")
    return [table_corners[coin] for coin in (1, 2, 3, 4)]


# ─── Calculs géométriques ───

def camera_compensation(x_coordinate: float, y_coordinate: float, geometry: Geometry, debug: bool) -> tuple[float, float]:
    """Corrige la position d'un point de l'image redressée pour la hauteur de la cible.

    La cible est posée à target_height_mm au-dessus de la table : elle apparaît décalée
    par rapport à sa position au sol. La correction rapproche le point du point
    d'aplomb de la caméra (camera_x_px, camera_y_px) d'une fraction target_height_mm / camera_height_mm,
    par un calcul de triangles semblables.

    debug : affiche les coordonnées de la caméra si True (option --debug).
    Retour : (x, y) en pixels, flottants non arrondis.

    Modèle approximatif, à reprendre : la correction ne tient compte que de triangles semblables.
    """
    if debug:
        print(f"x_camera: {geometry.camera_x_px}")
        print(f"y_camera: {geometry.camera_y_px}")

    x_cotangent = (geometry.camera_x_px - x_coordinate) / geometry.h_camera_px
    y_cotangent = (geometry.camera_y_px - y_coordinate) / geometry.h_camera_px

    x_correction = geometry.h_foam_px * x_cotangent
    y_correction = geometry.h_foam_px * y_cotangent

    x_compensated = x_coordinate + x_correction
    y_compensated = y_coordinate + y_correction
    return x_compensated, y_compensated


def get_direction(x_vect: float, y_vect: float) -> float | None:
    """Renvoie l'angle du vecteur (x_vect, y_vect) en degrés, entre 0 et 360.

    Repère image : Y vers le bas. Renvoie None si le vecteur est nul : pas d'orientation.
    """
    if x_vect == 0 and y_vect == 0:
        return None
    return math.degrees(math.atan2(y_vect, x_vect)) % 360


def imshow(name: str, image: np.ndarray) -> None:
    """Affiche image dans la fenêtre name, en recréant la fenêtre si elle a été fermée."""
    if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
        cv2.namedWindow(name, WINDOW_FLAGS)

    cv2.imshow(name, image)


# ─── Profiling ───

class FrameProfiler:
    """Mesure le temps (ms) de chaque étape de la boucle, frame par frame.

    Usage : start_frame() en début de frame, mark(nom) après chaque étape (le temps
    écoulé depuis le marqueur précédent est enregistré), end_frame() en fin de frame.
    save(path) écrit un CSV : une ligne par frame, une colonne par étape, plus total_ms.
    """

    def __init__(self) -> None:
        self.rows: list[dict[str, float]] = []
        self.current: dict[str, float] = {}
        self._last = time.perf_counter()

    def start_frame(self) -> None:
        self.current = {}
        self._last = time.perf_counter()

    def mark(self, stage: str) -> None:
        now = time.perf_counter()
        self.current[stage] = (now - self._last) * 1000
        self._last = now

    def end_frame(self) -> None:
        self.current["total_ms"] = sum(self.current.values())
        self.rows.append(self.current)

    def save(self, path: Path) -> None:
        """Écrit les frames mesurées dans path. Ne fait rien s'il n'y a aucune frame."""
        if not self.rows:
            return
        # Une colonne par étape vue au moins une fois (le robot absent supprime ses étapes)
        fieldnames = list(dict.fromkeys(stage for row in self.rows for stage in row))
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(self.rows)
        print(f"Profiling écrit dans {path} ({len(self.rows)} frames)")


# ─── Boucle principale ───

def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande : --debug (prints de debug), --headless (pas d'affichage)."""
    parser = argparse.ArgumentParser(description="Suivi du robot sur la piste par balises ArUco.")
    parser.add_argument("--debug", action="store_true", help="affiche les prints de debug")
    parser.add_argument("--headless", action="store_true", help="n'affiche rien avec OpenCV")
    return parser.parse_args()


def main() -> None:
    """Lit la caméra en boucle, suit le robot et écrit sa position dans Redis.

    Affiche l'image redressée (img_wrapped) et l'image avec le quadrilatère de la table.
    Quitte avec la touche q. En mode headless (option --headless, ou aucun écran détecté),
    rien n'est affiché : le programme tourne jusqu'à la fin de la caméra (Ctrl+C pour arrêter).
    """
    args = parse_args()
    debug = args.debug
    config = Config.load(get_config_dir())
    calibration = config.calibration
    constants = config.constants
    geometry = build_geometry(calibration)
    redis_client = RedisClient(config.redis)

    # ID de la balise du robot, correspondance ID de balise de la table -> numéro de coin (1 à 4)
    robot_id = constants.robot_id
    table_ids = constants.table_ids
    # Position de la cible en mm, envoyée à Redis
    target = calibration.target_position_mm

    # Dictionnaire et détecteur, créés une seule fois
    aruco_dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dictionary, cv2.aruco.DetectorParameters())
    # Fenêtre d'affichage à la taille de l'écran principal. Sans écran (ScreenInfoError), passage en headless.
    headless = args.headless
    if not headless:
        try:
            monitors = get_monitors()
        except ScreenInfoError:
            monitors = []
        if monitors:
            monitor = next((m for m in monitors if m.is_primary), monitors[0])
            cv2.namedWindow("img_wrapped", WINDOW_FLAGS)
            cv2.resizeWindow("img_wrapped", monitor.width, monitor.height)
        else:
            headless = True
            print("Aucun écran détecté : passage en mode headless, rien ne sera affiché.")
    if headless:
        print("Mode headless : pas d'affichage OpenCV. Arrêt avec Ctrl+C.")
    # Traitements graphiques (dessins, fenêtres) : faits seulement si on affiche
    display = not headless

    # Source vidéo : index et résolution dans configs.yml. Pour rejouer un enregistrement, utiliser cv2.VideoCapture(<chemin du fichier>).
    cap = cv2.VideoCapture(config.camera.index)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width_px)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height_px)
    # Buffer réduit à 1 image pour limiter la latence (pris en charge selon le backend de la caméra)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # 1. Coins de la table : détectés une seule fois, sur la première image. Ils ne bougent pas.
    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Aucune image reçue de la caméra")
    square = find_table_square(first_frame, detector, table_ids)
    # Matrice de redressement calculée une seule fois, car les coins ne bougent pas
    transform_matrix, warp_size = build_perspective(np.array(square), config.calibration)

    previous_frame_time = time.perf_counter()
    last_sent: tuple[float, float, float | None] | None = None
    # Profiling écrit dans PROFILING_PATH à la fin, y compris sur Ctrl+C
    profiler = FrameProfiler()
    atexit.register(profiler.save, PROFILING_PATH)

    while cap.isOpened():
        profiler.start_frame()
        ret, frame = cap.read()
        if not ret:
            break
        profiler.mark("lecture")

        current_frame_time = time.perf_counter()
        fps = 1 / (current_frame_time - previous_frame_time)
        previous_frame_time = current_frame_time

        # 2. Redressement de l'image, puis dessin du quadrilatère de la table (affichage seulement)
        img_wrapped = apply_perspective(frame, transform_matrix, warp_size)
        height, width, _ = img_wrapped.shape
        profiler.mark("redressement")
        if display:
            draw_numbers(frame, square, [1, 2, 3, 4])
            frame_with_square, _ = draw_field(frame, square, [1, 2, 3, 4])
        profiler.mark("dessin_quadrilatere")

        # 3. Recherche du robot dans l'image redressée, à chaque frame
        markers_foam = get_markers(img_wrapped, detector)
        robot = next((marker for marker in markers_foam if marker.id == robot_id), None)
        profiler.mark("detection")
        if robot is not None:
            if debug:
                print("robot found")
            robot_corners = robot.bbox[0]
            if debug:
                print("robot aruco corners ", robot_corners)
            x_coordinate, y_coordinate = get_marker_center_foam(robot)

            # Vecteur direction : du milieu du bord gauche (coins 0 et 3) vers le milieu du bord droit (coins 1 et 2)
            xa, ya = ((robot_corners[0] + robot_corners[3]) / 2).tolist()
            xb, yb = ((robot_corners[1] + robot_corners[2]) / 2).tolist()

            # Compensation de hauteur sur les deux extrémités du vecteur, puis angle en degrés (None si nul)
            xa_compensated, ya_compensated = camera_compensation(xa, ya, geometry, debug)
            xb_compensated, yb_compensated = camera_compensation(xb, yb, geometry, debug)
            x_vect = xb_compensated - xa_compensated
            y_vect = yb_compensated - ya_compensated
            direction = get_direction(x_vect, y_vect)

            # Compensation de hauteur du centre, puis passage au repère de la piste en mm
            x_coordinate_comp, y_coordinate_comp = camera_compensation(x_coordinate, y_coordinate, geometry, debug)
            x_coord_mm = geometry.mm_per_px * (x_coordinate_comp - geometry.origin_x)
            y_coord_mm = geometry.mm_per_px * (y_coordinate_comp - geometry.origin_y)

            if display:
                # Dessins de debug sur le robot (cv2 attend des entiers en pixels)
                draw_corners(img_wrapped, [(x_coordinate, y_coordinate)])
                # Croix rouge sur le centre du robot, avant compensation
                cv2.line(img_wrapped, (int(x_coordinate), 0), (int(x_coordinate), height), (0, 0, 255), 2)
                cv2.line(img_wrapped, (0, int(y_coordinate)), (width, int(y_coordinate)), (0, 0, 255), 2)
                # Vecteurs a (bleu) et b (magenta), tracés depuis l'origine de l'image
                cv2.line(img_wrapped, (0, 0), (int(xa_compensated), int(ya_compensated)), (255, 0, 0), 2)
                cv2.line(img_wrapped, (0, 0), (int(xb_compensated), int(yb_compensated)), (255, 0, 255), 2)
                draw_numbers(img_wrapped, get_marker_coordinates(markers_foam, 0), [marker.id for marker in markers_foam])
                # Croix verte sur le centre du robot, après compensation
                cv2.line(img_wrapped, (int(x_coordinate_comp), 0), (int(x_coordinate_comp), height), (0, 255, 0), 2)
                cv2.line(img_wrapped, (0, int(y_coordinate_comp)), (width, int(y_coordinate_comp)), (0, 255, 0), 2)
                # Vecteur direction après compensation, copié en (100, 100) pour lecture
                cv2.line(img_wrapped, (int(xa_compensated), int(ya_compensated)), (int(xb_compensated), int(yb_compensated)), (255, 0, 0), 2)
                cv2.line(img_wrapped, (100, 100), (100 + int(x_vect), 100 + int(y_vect)), (255, 0, 255), 2)

                # Coordonnées (mm) et direction (degrés) affichées sur l'image
                cv2.putText(img_wrapped, f"{x_coord_mm:.0f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img_wrapped, f"{y_coord_mm:.0f}", (130, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img_wrapped, "-" if direction is None else f"{direction:.0f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Affichage de debug avec un autre décalage (326, 217) que l'origine : à ignorer ou supprimer.
            # Ce décalage n'a rien à voir avec origin_x / origin_y.
            if debug:
                print("x_robot ", x_coordinate - 326)
                print("y_robot ", y_coordinate - 217)

            profiler.mark("robot_calcul_dessin")

            # Position du robot, puis cible fixe (position et direction de la configuration).
            # Envoyé seulement quand le robot est vu et que sa position a changé depuis le dernier envoi.
            robot_state = (x_coord_mm, y_coord_mm, direction)
            if robot_state != last_sent:
                redis_client.send(robot_state, (target.x, target.y, constants.target_direction))
                last_sent = robot_state
        profiler.mark("redis")

        if display:
            # 4. Repères de la piste (affichés à chaque frame)
            # Axes depuis l'origine : Y sur axis_y_length_px vers le bas, X jusqu'au bord de la piste
            cv2.line(img_wrapped, (geometry.origin_x, geometry.origin_y), (geometry.origin_x, constants.axis_y_length_px + geometry.offset_y), (255, 0, 0), 2)
            cv2.line(img_wrapped, (geometry.origin_x, geometry.origin_y), (calibration.reference_margins_px.x + geometry.offset_x, geometry.origin_y), (255, 0, 0), 2)
            # Cercle bleu à la cible. Conversion mm -> px avec mm_per_px, inverse de la conversion px -> mm des coordonnées envoyées
            cv2.circle(
                img_wrapped,
                center=(geometry.origin_x + int(target.x / geometry.mm_per_px), geometry.origin_y + int(target.y / geometry.mm_per_px)),
                radius=5, color=(255, 0, 0), thickness=-1,
            )
            # Noms des axes X, Y et de l'origine 0
            cv2.putText(img_wrapped, 'X', (410 + geometry.offset_x, 153 + geometry.offset_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(img_wrapped, 'Y', (153 + geometry.offset_x, 380 + geometry.offset_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(img_wrapped, '0', (190 + geometry.offset_x, 180 + geometry.offset_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            # FPS de la boucle, affichés sur chaque frame
            cv2.putText(img_wrapped, f"{fps:.1f} FPS", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            profiler.mark("dessins_piste")

            # 5. Affichage, puis sortie avec la touche q (waitKey attend 1 ms ; masque 0xFF pour les plateformes qui renvoient plus d'un octet)
            imshow('img_wrapped', img_wrapped)
            imshow('frame_with_square', frame_with_square)
            profiler.mark("affichage")
            key = cv2.waitKey(1) & 0xFF
            profiler.mark("waitkey")
            if key == ord('q'):
                break
        profiler.end_frame()

    # Libère la caméra et ferme les fenêtres
    cap.release()
    if display:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
