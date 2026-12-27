"""
Suivi du robot sur la piste à partir de balises ArUco.

Au démarrage, le programme repère une seule fois les 4 balises fixes de la table (IDs 20 à 23),
sur la première image où elles sont toutes visibles. Ensuite, pour chaque image de la caméra, il :
  1. repère le robot (balise robot_id, voir constants.yml) dans l'image redressée (vue de dessus de la piste),
     d'abord près de sa position précédente, puis dans toute l'image s'il n'y est pas ;
  2. calcule sa position (mm) et son orientation (degrés) ;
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
import math
import threading
import time

from .aruco_detection_definitions import *
import numpy as np
from pydantic.dataclasses import dataclass
from screeninfo import ScreenInfoError, get_monitors

from reperage_robot_autonome.config_manager import CalibrationConfig, Config
from reperage_robot_autonome.network import RedisClient
from reperage_robot_autonome.paths import get_config_dir

# Options d'affichage des fenêtres OpenCV
WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
# Durée maximale (secondes) d'attente d'une image où les 4 balises de la table sont visibles, au démarrage
TABLE_MARKERS_TIMEOUT = 15.0


@dataclass
class Geometry:
    """Grandeurs géométriques dérivées de calibration.yml, calculées une fois dans main().

    Les longueurs en pixels sont dans le repère de l'image redressée.
    """
    mm_per_px: float
    origin_x: float
    origin_y: float
    camera_x_px: float
    camera_y_px: float
    h_foam_px: float
    h_camera_px: float


def mm_per_px_of(calibration: CalibrationConfig) -> float:
    """Millimètres par pixel de l'image redressée (1800 mm / 800 px avec calibration.yml)."""
    return calibration.track.real_width_mm / calibration.track.width_px


def build_geometry(calibration: CalibrationConfig, origin_x: float, origin_y: float) -> Geometry:
    """Calcule les grandeurs géométriques à partir de la section calibration et de l'origine trouvée dans l'image."""
    mm_per_px = mm_per_px_of(calibration)
    # Point d'aplomb de la caméra : du repère de la piste (mm) à celui de l'image redressée (px), avec la même origine que le robot
    camera_x_px = origin_x + calibration.camera.position_mm.x / mm_per_px
    camera_y_px = origin_y + calibration.camera.position_mm.y / mm_per_px
    h_foam_px = calibration.robot.target_height_mm / mm_per_px
    h_camera_px = calibration.camera.height_mm / mm_per_px

    return Geometry(
        mm_per_px=mm_per_px,
        origin_x=origin_x,
        origin_y=origin_y,
        camera_x_px=camera_x_px,
        camera_y_px=camera_y_px,
        # Hauteurs de la cible et de la caméra converties de mm en pixels
        h_foam_px=h_foam_px,
        h_camera_px=h_camera_px,
    )


def get_markers(img: np.ndarray, detector: cv2.aruco.ArucoDetector) -> list[ArucoMarker]:
    """Détecte les balises ArUco présentes dans img avec le détecteur donné.

    Retour : une ArucoMarker par balise (identifiant et coins). Liste vide si aucune balise n'est trouvée.
    """
    bboxes, ids, _ = detector.detectMarkers(img)
    # ids peut être de forme (N, 1) ou (N,) selon la version d'OpenCV : on l'aplatit
    return [ArucoMarker(id=int(marker_id), bbox=bbox) for bbox, marker_id in zip(bboxes, ids.ravel())]


def find_table_markers(cap: cv2.VideoCapture, detector: cv2.aruco.ArucoDetector, table_ids: dict[int, int], timeout: float = TABLE_MARKERS_TIMEOUT) -> dict[int, ArucoMarker]:
    """Lit la caméra jusqu'à une image où toutes les balises de la table sont visibles. Renvoie {id de balise : ArucoMarker}.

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
        table_markers = {marker.id: marker for marker in get_markers(frame, detector) if marker.id in table_ids}
        missing_ids = sorted(set(table_ids) - set(table_markers))
        if not missing_ids:
            return table_markers
        if frame_count == 1:
            print(f"Balises de table non vues sur la première image (IDs {missing_ids}) : nouvel essai pendant {timeout:.0f} s au plus.")

    if frame_count == 0:
        raise RuntimeError(f"Aucune image reçue de la caméra en {timeout:.0f} s")
    raise RuntimeError(f"Balises de table non vues en {timeout:.0f} s ({frame_count} images) : IDs {missing_ids} absents de la dernière image")


def find_robot(
    frame: np.ndarray, transform_matrix: np.ndarray, warp_size: tuple[int, int], detector: cv2.aruco.ArucoDetector,
    robot_id: int, previous_center: tuple[float, float] | None, search_size: int,
) -> ArucoMarker | None:
    """Cherche la balise du robot dans frame. Renvoie ses coins dans le repère de l'image redressée, ou None.

    Entre deux images le robot bouge peu : si sa position précédente est connue (previous_center, en pixels de
    l'image redressée), seul un carré de search_size pixels autour d'elle est redressé et analysé. S'il n'y est
    pas, la recherche est refaite sur toute l'image, avec la même frame : le robot n'est jamais vu en retard.
    """
    if previous_center is not None:
        # Coin haut-gauche du carré, gardé dans l'image redressée. Entier : les pixels sont les mêmes que dans l'image entière
        left, top = (
            max(0, min(round(center - search_size / 2), size - search_size))
            for center, size in zip(previous_center, warp_size)
        )
        translation = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=np.float64)
        area = apply_perspective(frame, translation @ transform_matrix, (search_size, search_size))
        for marker in get_markers(area, detector):
            if marker.id == robot_id:
                return ArucoMarker(id=marker.id, bbox=marker.bbox + np.array([left, top], dtype=np.float32))

    img_wrapped = apply_perspective(frame, transform_matrix, warp_size)
    return next((marker for marker in get_markers(img_wrapped, detector) if marker.id == robot_id), None)


def find_origin_px(table_markers: dict[int, ArucoMarker], transform_matrix: np.ndarray, calibration: CalibrationConfig) -> tuple[float, float]:
    """Origine de la piste (coin haut-gauche) dans l'image redressée, en pixels.

    Les coins des balises de la table sont projetés dans l'image redressée. La taille d'une balise
    se mesure sur ses côtés (moyenne des 4 côtés de chaque balise), sa demi-taille sert de décalage.
    Le point de référence d'une balise est son coin 0 (celui du quadrilatère). Il s'agit du coin
    inférieur droit : le centre de la balise est donc à -demi-balise en x et en y de ce point.
    Origine = centre de la balise de référence - sa position dans le repère de la piste (mm, converti en px).
    """
    warped_corners = {
        marker_id: cv2.perspectiveTransform(marker.bbox[0].reshape(-1, 1, 2).astype(np.float32), transform_matrix).reshape(-1, 2)
        for marker_id, marker in table_markers.items()
    }
    side_px = float(np.mean([np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).mean() for corners in warped_corners.values()]))
    half_side_px = side_px / 2
    ref_x, ref_y = warped_corners[calibration.origin_tag.id][0]
    mm_per_px = mm_per_px_of(calibration)
    position = calibration.origin_tag.position_mm
    return (
        float(ref_x) - half_side_px - position.x / mm_per_px,
        float(ref_y) - half_side_px - position.y / mm_per_px,
    )


# ─── Calculs géométriques ───

def camera_compensation(x_coordinate: float, y_coordinate: float, geometry: Geometry, debug: bool) -> tuple[float, float]:
    """Corrige la position d'un point de l'image redressée pour la hauteur de la cible.

    La cible est posée à target_height_mm au-dessus de la table : elle apparaît décalée
    par rapport à sa position au sol. La correction rapproche le point du point
    d'aplomb de la caméra (camera_x_px, camera_y_px) d'une fraction target_height_mm / camera_height_mm,
    par un calcul de triangles semblables.

    debug : affiche les coordonnées de la caméra si True (option --debug).
    Retour : (x, y) en pixels, flottants non arrondis.

    Le calcul est exact pour une caméra sans distorsion : sa précision dépend de la position et de la hauteur
    de la caméra et de la hauteur de la cible, données dans calibration.yml.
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


# ─── Lecture de la caméra ───

class LatestFrameReader:
    """Lit la caméra dans un thread et ne garde que la dernière image.

    La boucle principale traite l'image pendant que le thread lit la suivante, au lieu
    d'attendre la caméra puis de traiter. read() attend qu'une nouvelle image soit disponible,
    et renvoie None quand la caméra ne fournit plus d'images.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self.frame: np.ndarray | None = None
        self.new_frame = threading.Event()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.frame = None
                self.new_frame.set()
                break
            self.frame = frame
            self.new_frame.set()

    def read(self) -> np.ndarray | None:
        """Attend la prochaine image et la renvoie, ou None si la caméra s'est arrêtée."""
        self.new_frame.wait()
        self.new_frame.clear()
        return self.frame

    def stop(self) -> None:
        """Arrête le thread de lecture avant de libérer la caméra."""
        self.running = False
        self.thread.join(timeout=2)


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
    redis_client = RedisClient(config.redis)

    # ID de la balise du robot, correspondance ID de balise de la table -> numéro de coin (1 à 4)
    robot_id = constants.robot_id
    table_ids = constants.table_ids
    # Position de la cible en mm, envoyée à Redis
    target = calibration.target_position_mm

    # Dictionnaire et détecteur, créés une seule fois
    aruco_dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector_parameters = cv2.aruco.DetectorParameters()
    # Coins des balises affinés sous le pixel (par défaut, OpenCV ne les affine pas) : position et angle plus précis
    detector_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dictionary, detector_parameters)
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

    # 1. Coins de la table : détectés une seule fois, sur la première image où ils sont tous visibles. Ils ne bougent pas.
    table_markers = find_table_markers(cap, detector, table_ids)
    coin_to_id = {coin: marker_id for marker_id, coin in table_ids.items()}
    square = [get_marker_coordinates([table_markers[coin_to_id[coin]]], 0)[0] for coin in (1, 2, 3, 4)]
    # Matrice de redressement calculée une seule fois, car les coins ne bougent pas
    transform_matrix, warp_size = build_perspective(np.array(square), config.calibration)
    # Origine de la piste dans l'image redressée, mesurée une seule fois à partir des balises de la table
    origin_x, origin_y = find_origin_px(table_markers, transform_matrix, calibration)
    geometry = build_geometry(calibration, origin_x, origin_y)
    # Numéros des balises de la table et leurs positions dans l'image redressée (affichage seulement)
    table_labels = [coin_to_id[coin] for coin in (1, 2, 3, 4)]
    table_points = cv2.perspectiveTransform(np.array(square, dtype=np.float32).reshape(-1, 1, 2), transform_matrix).reshape(-1, 2).tolist()

    previous_frame_time = time.perf_counter()
    last_sent: tuple[float, float, float | None] | None = None
    # Centre du robot sur l'image précédente (pixels de l'image redressée), None s'il n'y était pas visible
    previous_center: tuple[float, float] | None = None

    reader = LatestFrameReader(cap)
    while True:
        frame = reader.read()
        if frame is None:
            break

        current_frame_time = time.perf_counter()
        fps = 1 / (current_frame_time - previous_frame_time)
        previous_frame_time = current_frame_time

        # 2. Recherche du robot, à chaque frame. Faite avant les dessins, qui modifient frame
        robot = find_robot(frame, transform_matrix, warp_size, detector, robot_id, previous_center, constants.robot_search_size_px)
        previous_center = None if robot is None else get_marker_center_foam(robot)

        # 3. Redressement de toute l'image et dessin du quadrilatère de la table (affichage seulement)
        if display:
            img_wrapped = apply_perspective(frame, transform_matrix, warp_size)
            height, width, _ = img_wrapped.shape
            draw_numbers(frame, square, [1, 2, 3, 4])
            frame_with_square, _ = draw_field(frame, square, [1, 2, 3, 4])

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
                draw_numbers(img_wrapped, get_marker_coordinates([robot], 0) + table_points, [robot_id] + table_labels)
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


            # Position du robot, puis cible fixe (position et direction de la configuration).
            # Envoyé seulement quand le robot est vu et que sa position a changé depuis le dernier envoi.
            robot_state = (x_coord_mm, y_coord_mm, direction)
            if robot_state != last_sent:
                redis_client.send(robot_state, (target.x, target.y, constants.target_direction))
                last_sent = robot_state

        if display:
            # 4. Repères de la piste (affichés à chaque frame). cv2 attend des entiers : arrondi pour l'affichage seulement
            ox, oy = int(geometry.origin_x), int(geometry.origin_y)
            # Axes X et Y depuis l'origine, de longueur axis_length_px (px)
            cv2.line(img_wrapped, (ox, oy), (ox + constants.axis_length_px, oy), (255, 0, 0), 2)
            cv2.line(img_wrapped, (ox, oy), (ox, oy + constants.axis_length_px), (255, 0, 0), 2)
            # Cercle bleu à la cible. Conversion mm -> px avec mm_per_px, inverse de la conversion px -> mm des coordonnées envoyées
            cv2.circle(
                img_wrapped,
                center=(ox + int(target.x / geometry.mm_per_px), oy + int(target.y / geometry.mm_per_px)),
                radius=5, color=(255, 0, 0), thickness=-1,
            )
            # Noms des axes X, Y et de l'origine 0, placés par rapport à l'origine
            cv2.putText(img_wrapped, 'X', (ox + 123, oy - 33), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(img_wrapped, 'Y', (ox - 134, oy + 194), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(img_wrapped, '0', (ox - 97, oy - 6), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            # FPS de la boucle, affichés sur chaque frame
            cv2.putText(img_wrapped, f"{fps:.1f} FPS", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # 5. Affichage, puis sortie avec la touche q
            imshow('img_wrapped', img_wrapped)
            imshow('frame_with_square', frame_with_square)
            # pollKey à chaque frame : c'est lui qui repeint les fenêtres. Appelé moins souvent, l'affichage
            # saute des images et les FPS écrits à l'écran ne correspondent plus à ce qu'on voit.
            # Masque 0xFF pour les plateformes qui renvoient plus d'un octet
            if (cv2.pollKey() & 0xFF) == ord('q'):
                break

    # Libère la caméra et ferme les fenêtres
    reader.stop()
    cap.release()
    if display:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
