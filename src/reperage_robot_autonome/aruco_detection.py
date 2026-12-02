"""
Suivi du robot sur la piste à partir de balises ArUco.

Pour chaque image de la caméra, le programme :
  1. repère les 4 balises fixes de la table (IDs 20 à 23) ;
  2. redresse l'image pour obtenir une vue de dessus de la piste ;
  3. repère le robot (balise robot_id, voir constants.yml) et calcule sa position (mm) et son orientation (degrés) ;
  4. écrit ces valeurs dans Redis.

Repère de la piste (après redressement) : origine au coin haut-gauche de la piste,
X vers la droite, Y vers le bas. Les coordonnées sont en mm.

Lancer ce fichier depuis la racine du projet :
    uv run python src/reperage_robot_autonome/aruco_detection.py
Les modules du projet sont importés par leur nom simple (from aruco_detection_definitions import *) :
cela ne marche que si src/reperage_robot_autonome/ est dans sys.path, donc en lançant ce fichier directement.

Les prints de debug et les dessins de debug sont activés par DEBUG, en haut du fichier.
Les valeurs dérivées de la calibration sont calculées une fois dans main() (build_geometry).
"""
import math

from aruco_detection_definitions import *
import numpy as np
from pydantic.dataclasses import dataclass
from screeninfo import get_monitors

from reperage_robot_autonome.config_manager import CalibrationConfig, Config
from reperage_robot_autonome.network import RedisClient
from reperage_robot_autonome.paths import get_config_dir

# Affiche les prints de debug si True
DEBUG = True
# Options d'affichage des fenêtres OpenCV
WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO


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
    if ids is None:
        return []
    # ids peut être de forme (N, 1) ou (N,) selon la version d'OpenCV : on l'aplatit
    return [ArucoMarker(id=int(marker_id), bbox=bbox) for bbox, marker_id in zip(bboxes, ids.ravel())]


# ─── Calculs géométriques ───

def camera_compensation(x_coordinate: float, y_coordinate: float, geometry: Geometry) -> tuple[int, int]:
    """Corrige la position d'un point de l'image redressée pour la hauteur de la cible.

    La cible est posée à target_height_mm au-dessus de la table : elle apparaît décalée
    par rapport à sa position au sol. La correction rapproche le point du point
    d'aplomb de la caméra (camera_x_px, camera_y_px) d'une fraction target_height_mm / camera_height_mm,
    par un calcul de triangles semblables.

    Retour : (x, y) en pixels, entiers.

    Modèle approximatif, à reprendre : la correction ne tient compte que de triangles semblables.
    """
    if DEBUG:
        print(f"x_camera: {geometry.camera_x_px}")
        print(f"y_camera: {geometry.camera_y_px}")

    x_cotangent = (geometry.camera_x_px - x_coordinate) / geometry.h_camera_px
    y_cotangent = (geometry.camera_y_px - y_coordinate) / geometry.h_camera_px

    x_correction = geometry.h_foam_px * x_cotangent
    y_correction = geometry.h_foam_px * y_cotangent

    x_compensated = x_coordinate + x_correction
    y_compensated = y_coordinate + y_correction
    return int(x_compensated), int(y_compensated)


def get_direction(x_vect: float, y_vect: float) -> float:
    """Renvoie l'angle du vecteur (x_vect, y_vect) en degrés, entre 0 et 360.

    Repère image : Y vers le bas. Vecteur nul : renvoie -1.
    """
    if x_vect == 0 and y_vect == 0:
        return -1  # vecteur nul : pas d'orientation
    return math.degrees(math.atan2(y_vect, x_vect)) % 360


def imshow(name: str, image: np.ndarray) -> None:
    """Affiche image dans la fenêtre name, en recréant la fenêtre si elle a été fermée."""
    if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
        cv2.namedWindow(name, WINDOW_FLAGS)

    cv2.imshow(name, image)


# ─── Boucle principale ───

def main() -> None:
    """Lit la caméra en boucle, suit le robot et écrit sa position dans Redis.

    Affiche l'image redressée (img_wrapped) et l'image avec le quadrilatère de la table.
    Quitte avec la touche q.
    """
    config = Config.load(get_config_dir())
    calibration = config.calibration
    constants = config.constants
    geometry = build_geometry(calibration)
    redis_client = RedisClient(config.redis)

    # ID de la balise du robot, correspondance ID de balise de la table -> numéro de coin (1 à 4)
    robot_id = constants.robot_id
    table_ids = constants.table_ids
    # Coins 1 à 4 de la table, initialisés avec initial_table_corners (constants.yml) puis mis à jour
    # à chaque frame. Un coin caché garde sa dernière position connue.
    table_corners = [list(corner) for corner in constants.initial_table_corners]
    # Position de la cible en mm, envoyée à Redis
    target = calibration.target_position_mm

    # Dictionnaire et détecteur, créés une seule fois
    aruco_dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dictionary, cv2.aruco.DetectorParameters())
    # Fenêtre d'affichage à la taille de l'écran principal
    monitors = get_monitors()
    monitor = next((m for m in monitors if m.is_primary), monitors[0])
    cv2.namedWindow("img_wrapped", WINDOW_FLAGS)
    cv2.resizeWindow("img_wrapped", monitor.width, monitor.height)

    # Source vidéo : index et résolution dans configs.yml. Pour rejouer un enregistrement, utiliser cv2.VideoCapture(<chemin du fichier>).
    cap = cv2.VideoCapture(config.camera.index)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width_px)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height_px)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Balises de la table : on met à jour les coins vus, les coins cachés gardent leur position
        markers = get_markers(frame, detector)
        left_corners = get_marker_coordinates(markers, 0)
        right_corners = get_marker_coordinates(markers, 1)
        for marker, corner in zip(markers, left_corners):
            if marker.id in table_ids:
                table_corners[table_ids[marker.id] - 1] = corner

        # 2. Redressement de l'image. Fait avant les dessins de debug, qui modifient frame.
        img_wrapped = four_point_transform(frame, np.array(table_corners), config.calibration)
        height, width, _ = img_wrapped.shape

        # Dessins de debug sur la frame d'origine (contours des balises, coins, numéros, quadrilatère)
        cv2.aruco.drawDetectedMarkers(frame, [marker.bbox for marker in markers])
        draw_corners(frame, left_corners)
        draw_corners(frame, right_corners)
        draw_numbers(frame, table_corners, [1, 2, 3, 4])
        show_spec(frame, left_corners)
        frame_with_square, _ = draw_field(frame, table_corners, [1, 2, 3, 4])

        # 3. Recherche du robot dans l'image redressée
        markers_foam = get_markers(img_wrapped, detector)
        robot = next((marker for marker in markers_foam if marker.id == robot_id), None)
        if robot is not None:
            if DEBUG:
                print("robot found")
            robot_corners = robot.bbox[0]
            if DEBUG:
                print("robot aruco corners ", robot_corners)
            center = get_marker_center_foam(robot)
            x_coordinate, y_coordinate = center

            # Vecteur direction : du milieu du bord gauche (coins 0 et 3) vers le milieu du bord droit (coins 1 et 2)
            xa, ya = (robot_corners[0] + robot_corners[3]) / 2
            xb, yb = (robot_corners[1] + robot_corners[2]) / 2

            # Compensation de hauteur sur les deux extrémités du vecteur, puis angle en degrés
            xa_compensated, ya_compensated = camera_compensation(xa, ya, geometry)
            xb_compensated, yb_compensated = camera_compensation(xb, yb, geometry)
            x_vect = xb_compensated - xa_compensated
            y_vect = yb_compensated - ya_compensated
            direction = int(get_direction(x_vect, y_vect))

            # Compensation de hauteur du centre, puis passage au repère de la piste en mm
            x_coordinate_comp, y_coordinate_comp = camera_compensation(x_coordinate, y_coordinate, geometry)
            x_coord_mm = geometry.mm_per_px * (x_coordinate_comp - geometry.origin_x)
            y_coord_mm = geometry.mm_per_px * (y_coordinate_comp - geometry.origin_y)

            # Dessins de debug sur le robot
            draw_corners(img_wrapped, [center])
            # Croix rouge sur le centre du robot, avant compensation
            cv2.line(img_wrapped, (x_coordinate, 0), (x_coordinate, height), (0, 0, 255), 2)
            cv2.line(img_wrapped, (0, y_coordinate), (width, y_coordinate), (0, 0, 255), 2)
            # Vecteurs a (bleu) et b (magenta), tracés depuis l'origine de l'image
            cv2.line(img_wrapped, (0, 0), (xa_compensated, ya_compensated), (255, 0, 0), 2)
            cv2.line(img_wrapped, (0, 0), (xb_compensated, yb_compensated), (255, 0, 255), 2)
            draw_numbers(img_wrapped, get_marker_coordinates(markers_foam, 0), [marker.id for marker in markers_foam])
            # Croix verte sur le centre du robot, après compensation
            cv2.line(img_wrapped, (x_coordinate_comp, 0), (x_coordinate_comp, height), (0, 255, 0), 2)
            cv2.line(img_wrapped, (0, y_coordinate_comp), (width, y_coordinate_comp), (0, 255, 0), 2)
            # Vecteur direction après compensation, copié en (100, 100) pour lecture
            cv2.line(img_wrapped, (xa_compensated, ya_compensated), (xb_compensated, yb_compensated), (255, 0, 0), 2)
            cv2.line(img_wrapped, (100, 100), (100 + x_vect, 100 + y_vect), (255, 0, 255), 2)

            # Affichage de debug avec un autre décalage (326, 217) que l'origine : à ignorer ou supprimer.
            # Ce décalage n'a rien à voir avec origin_x / origin_y.
            if DEBUG:
                print("x_robot ", x_coordinate - 326)
                print("y_robot ", y_coordinate - 217)

            # Coordonnées (mm) et direction (degrés) affichées sur l'image
            cv2.putText(img_wrapped, format(int(x_coord_mm)), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(img_wrapped, format(int(y_coord_mm)), (130, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(img_wrapped, format(direction), (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Position du robot, puis cible fixe (position et direction de la configuration).
            # Envoyé seulement quand le robot est vu : pas de valeur figée sur les frames sans robot.
            redis_client.send((x_coord_mm, y_coord_mm, direction), (target.x, target.y, constants.target_direction))

        # 4. Repères de la piste (affichés à chaque frame)
        # Axes depuis l'origine : Y sur axis_y_length_px vers le bas, X jusqu'au bord de la piste
        cv2.line(img_wrapped, (geometry.origin_x, geometry.origin_y), (geometry.origin_x, constants.axis_y_length_px + geometry.offset_y), (255, 0, 0), 2)
        cv2.line(img_wrapped, (geometry.origin_x, geometry.origin_y), (calibration.reference_margins_px.x + geometry.offset_x, geometry.origin_y), (255, 0, 0), 2)
        # Cercle bleu à la cible. Conversion mm -> px avec target_draw_scale, qui n'est pas mm_per_px (2.25) : à harmoniser
        cv2.circle(
            img_wrapped,
            center=(geometry.origin_x + int(target.x / constants.target_draw_scale), geometry.origin_y + int(target.y / constants.target_draw_scale)),
            radius=5, color=(255, 0, 0), thickness=-1,
        )
        # Noms des axes X, Y et de l'origine 0
        cv2.putText(img_wrapped, 'X', (410 + geometry.offset_x, 153 + geometry.offset_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(img_wrapped, 'Y', (153 + geometry.offset_x, 380 + geometry.offset_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(img_wrapped, '0', (190 + geometry.offset_x, 180 + geometry.offset_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # 5. Affichage, puis sortie avec la touche q (waitKey attend 1 ms)
        imshow('img_wrapped', img_wrapped)
        imshow('frame_with_square', frame_with_square)
        if cv2.waitKey(1) == ord('q'):
            break

    # Libère la caméra et ferme les fenêtres
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
