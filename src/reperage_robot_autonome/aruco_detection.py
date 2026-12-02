"""
Suivi du robot sur la piste à partir de balises ArUco.

Pour chaque image de la caméra, le programme :
  1. repère les 4 balises fixes de la table (IDs 20 à 23) ;
  2. redresse l'image pour obtenir une vue de dessus de la piste ;
  3. repère le robot (balise ID 10) et calcule sa position (mm) et son orientation (degrés) ;
  4. écrit ces valeurs dans Redis.

Repère de la piste (après redressement) : origine au coin haut-gauche de la piste,
X vers la droite, Y vers le bas. Les coordonnées sont en mm.

Lancer ce fichier directement (python aruco_detection.py) : les modules du projet
sont importés par leur nom simple, ce qui ne marche que dans ce dossier.
"""
import math
import time

from aruco_detection_definitions import *
import numpy as np

from reperage_robot_autonome.config_manager import Config
from reperage_robot_autonome.network import RedisClient
from reperage_robot_autonome.paths import config_path

config = Config.load_from_yml(config_path)
calibration = config.calibration
# mm par pixel (1800 mm / 800 px avec configs.yml)
mm_per_px = calibration.track.real_width_mm / calibration.track.width_px
# Hauteur de l'image redressée entre les balises du bas et du haut (pixels)
max_height = int(calibration.track.width_px * calibration.track.real_height_mm / calibration.track.real_width_mm)

WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO


def get_markers(img, detector) -> tuple[list[np.ndarray], list[int] | None]:
    """Détecte les balises ArUco présentes dans img avec le détecteur donné.

    Retour : (bboxes, ids). Bboxes contient les coins de chaque balise.
    ids contient les identifiants dans l'ordre de détection (non triés), sous forme de
    scalaires numpy (np.int32), ou None si aucune balise n'est trouvée.
    """
    bboxes, ids, _ = detector.detectMarkers(img)
    return list(bboxes), (list(ids) if ids is not None else None)


# Origine de la piste dans l'image redressée. La calibration d'origine donne (287, 186) avec
# des marges de 400 / 300 px : on décale ces valeurs quand les marges changent, pour que
# les coordonnées en mm restent les mêmes.
OFFSET_X = calibration.margins.side_px - 400
OFFSET_Y = calibration.margins.top_px - 300
ORIGIN_X = 287 + OFFSET_X
ORIGIN_Y = 186 + OFFSET_Y

# ─── État initial ───
# Coins de départ de la table. Ils sont remplacés dès que les balises sont vues.
init_loc_1 = [10, 400]
init_loc_2 = [400, 400]
init_loc_3 = [400, 10]
init_loc_4 = [10, 10]
# Coins 1 à 4 de la table. Un coin caché garde sa dernière position connue.
table_corners = [init_loc_1, init_loc_2, init_loc_3, init_loc_4]
# ID de la balise du robot
robot_id = 3 # 10

# Correspondance ID de balise de la table -> numéro de coin (1 à 4).
# Ordre supposé : 1 bas-gauche, 2 haut-gauche, 3 haut-droit, 4 bas-droit
# (d'après l'ancien commentaire, à vérifier avec « Dimensions piste et accessoires.txt »).
table_ids = {21: 1, 23: 2, 22: 3, 20: 4}


# ─── Calculs géométriques ───

def camera_compensation(x_coordinate, y_coordinate):
    """Corrige la position d'un point de l'image redressée pour la hauteur de la cible.

    La cible est posée à target_height_mm au-dessus de la table : elle apparaît décalée
    par rapport à sa position au sol. La correction rapproche le point du point
    d'aplomb de la caméra (x_camera, y_camera) d'une fraction target_height_mm / camera_height_mm,
    par un calcul de triangles semblables.

    Retour : (x, y) en pixels, entiers.

    Modèle à reprendre (ancien commentaire « fonction à reprendre »).
    """
    # Hauteurs converties de mm en pixels
    h_foam = calibration.robot.target_height_mm / mm_per_px
    h_camera = calibration.camera.height_mm / mm_per_px
    # Point d'aplomb de la caméra dans le repère de l'image redressée.
    # Décalages mesurés (-40 mm en X, 200 mm + 570 mm en Y) par rapport aux bords de la piste.
    x_camera = -40 / mm_per_px + calibration.track.width_px / 2 + calibration.margins.side_px
    y_camera = 200 / mm_per_px + 570 / mm_per_px + max_height + calibration.margins.top_px
    print(f"x_camera: {x_camera}")
    print(f"y_camera: {y_camera}")

    x_cotangent = (x_camera - x_coordinate) / h_camera
    y_cotangent = (y_camera - y_coordinate) / h_camera

    x_correction = h_foam * x_cotangent
    y_correction = h_foam * y_cotangent

    x_compensated = x_coordinate + x_correction
    y_compensated = y_coordinate + y_correction
    return int(x_compensated), int(y_compensated)


def get_alpha(x_vect, y_vect):
    """Renvoie l'angle du vecteur (x_vect, y_vect) en degrés, entre 0 et 360.

    Repère image : Y vers le bas. Vecteur nul : renvoie -1.
    """
    if x_vect == 0 and y_vect == 0:
        return -1  # vecteur nul : pas d'orientation
    return math.degrees(math.atan2(y_vect, x_vect)) % 360


def imshow(name: str, image: np.ndarray):
    if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
        cv2.namedWindow(name, WINDOW_FLAGS)

    cv2.imshow(name, image)


# ─── Boucle principale ───

def main():
    """Lit la caméra en boucle, suit le robot et écrit sa position dans Redis.

    Quitte avec la touche q.
    """
    redis_client = RedisClient(config.redis)

    # Dictionnaire et détecteur, créés une seule fois
    aruco_dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dictionary, cv2.aruco.DetectorParameters())
    cv2.namedWindow("img_wrapped", WINDOW_FLAGS)
    cv2.resizeWindow("img_wrapped", 1366, 768)

    # Source vidéo : caméra d'index 1. Pour rejouer un enregistrement, utiliser cv2.VideoCapture(<chemin du fichier>).
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Balises de la table : on met à jour les coins vus, les coins cachés gardent leur position
        markers, ids = get_markers(frame, detector)
        left_corners, _ = get_marker_coordinates(markers, ids, 0)
        right_corners, _ = get_marker_coordinates(markers, ids, 1)
        if ids is not None:
            for marker_id, corner in zip(ids, left_corners):
                if marker_id in table_ids:
                    table_corners[table_ids[marker_id] - 1] = corner

        # 2. Redressement de l'image. Fait avant les dessins de debug, qui modifient frame.
        img_wrapped = four_point_transform(frame, np.array(table_corners), config.calibration)
        height, width, _ = img_wrapped.shape

        # Dessins de debug sur la frame d'origine
        cv2.aruco.drawDetectedMarkers(frame, markers)
        draw_corners(frame, left_corners)
        draw_corners(frame, right_corners)
        draw_numbers(frame, table_corners, [1, 2, 3, 4])
        show_spec(frame, left_corners)
        frame_with_square, _ = draw_field(frame, table_corners, [1, 2, 3, 4])

        # 3. Recherche du robot dans l'image redressée
        marker_foam, ids_foam = get_markers(img_wrapped, detector)
        if ids_foam is not None and robot_id in ids_foam:
            print("robot found")
            i = ids_foam.index(robot_id)
            robot_corners = marker_foam[i][0]
            print("robot aruco corners ", robot_corners)
            center_corner = get_marker_center_foam([marker_foam[i]])
            x_coordinate, y_coordinate = center_corner[0]

            # Vecteur direction : du milieu du bord gauche (coins 0 et 3) vers le milieu du bord droit (coins 1 et 2)
            xa, ya = (robot_corners[0] + robot_corners[3]) / 2
            xb, yb = (robot_corners[1] + robot_corners[2]) / 2

            # Compensation de hauteur sur les deux extrémités du vecteur, puis angle en degrés
            xa_compensated, ya_compensated = camera_compensation(xa, ya)
            xb_compensated, yb_compensated = camera_compensation(xb, yb)
            x_vect = xb_compensated - xa_compensated
            y_vect = yb_compensated - ya_compensated
            direction = int(get_alpha(x_vect, y_vect))

            # Compensation de hauteur du centre, puis passage au repère de la piste en mm
            x_coordinate_comp, y_coordinate_comp = camera_compensation(x_coordinate, y_coordinate)
            x_coord_mm = mm_per_px * (x_coordinate_comp - ORIGIN_X)
            y_coord_mm = mm_per_px * (y_coordinate_comp - ORIGIN_Y)

            # Dessins de debug sur le robot
            draw_corners(img_wrapped, center_corner)
            # Croix rouge sur le centre du robot, avant compensation
            cv2.line(img_wrapped, (center_corner[0][0], 0), (center_corner[0][0], height), (0, 0, 255), 2)
            cv2.line(img_wrapped, (0, center_corner[0][1]), (width, center_corner[0][1]), (0, 0, 255), 2)
            # Vecteurs a (bleu) et b (magenta), tracés depuis l'origine de l'image
            cv2.line(img_wrapped, (0, 0), (xa_compensated, ya_compensated), (255, 0, 0), 2)
            cv2.line(img_wrapped, (0, 0), (xb_compensated, yb_compensated), (255, 0, 255), 2)
            draw_numbers(img_wrapped, get_marker_coordinates(marker_foam, ids_foam, 0)[0], ids_foam)
            # Croix verte sur le centre du robot, après compensation
            cv2.line(img_wrapped, (x_coordinate_comp, 0), (x_coordinate_comp, height), (0, 255, 0), 2)
            cv2.line(img_wrapped, (0, y_coordinate_comp), (width, y_coordinate_comp), (0, 255, 0), 2)
            # Vecteur direction après compensation, copié en (100, 100) pour lecture
            cv2.line(img_wrapped, (xa_compensated, ya_compensated), (xb_compensated, yb_compensated), (255, 0, 0), 2)
            cv2.line(img_wrapped, (100, 100), (100 + x_vect, 100 + y_vect), (255, 0, 255), 2)

            # Affichage de debug avec un autre décalage (326, 217) que l'origine : à ignorer ou supprimer
            print("x_robot ", center_corner[0][0] - 326)
            print("y_robot ", center_corner[0][1] - 217)

            # Coordonnées (mm) et direction (degrés) affichées sur l'image
            cv2.putText(img_wrapped, format(int(x_coord_mm)), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(img_wrapped, format(int(y_coord_mm)), (130, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(img_wrapped, format(direction), (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Position du robot, puis cible fixe (800, 800) mm et direction 0.
            # Envoyé seulement quand le robot est vu : pas de valeur figée sur les frames sans robot.
            redis_client.send((x_coord_mm, y_coord_mm, direction), (800, 800, 0))

        # 4. Repères de la piste (affichés à chaque frame)
        # Axes depuis l'origine : Y sur 333 px vers le bas, X jusqu'au bord de la piste
        cv2.line(img_wrapped, (ORIGIN_X, ORIGIN_Y), (ORIGIN_X, 333 + OFFSET_Y), (255, 0, 0), 2)
        cv2.line(img_wrapped, (ORIGIN_X, ORIGIN_Y), (400 + OFFSET_X, ORIGIN_Y), (255, 0, 0), 2)
        # Cercle bleu à la cible. Conversion mm -> px avec 2.151, qui n'est pas mm_per_px (1800 / 800 = 2.25) : à harmoniser
        cv2.circle(img_wrapped, center=(ORIGIN_X + int((800 / 2.151)), ORIGIN_Y + int((800 / 2.151))), radius=5, color=(255, 0, 0), thickness=-1)
        # Noms des axes X, Y et de l'origine 0
        cv2.putText(img_wrapped, 'X', (410 + OFFSET_X, 153 + OFFSET_Y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(img_wrapped, 'Y', (153 + OFFSET_X, 380 + OFFSET_Y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(img_wrapped, '0', (190 + OFFSET_X, 180 + OFFSET_Y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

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
