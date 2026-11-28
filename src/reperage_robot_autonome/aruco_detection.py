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
import redis
import time
import math
import socket
import struct
import cv2
import numpy as np
from aruco_detection_definitions import *

# Active l'écriture des positions dans Redis (nécessite un serveur sur localhost:6379)
reseau1 = True

# ─── Connexion TCP vers le PC de contrôle (désactivée dans le flux principal) ───

def tcp_connect():
    """Ouvre ou rouvre la connexion TCP vers TCP_HOST:TCP_PORT.

    En cas d'échec, tcp_socket reste à None.
    """
    global tcp_socket
    try:
        if tcp_socket:
            tcp_socket.close()
        tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp_socket.settimeout(2.0)
        tcp_socket.connect((TCP_HOST, TCP_PORT))
        print(f"[TCP] Connecté à {TCP_HOST}:{TCP_PORT}")
    except Exception as e:
        print(f"[TCP] Erreur connexion : {e}")
        tcp_socket = None


def tcp_send_position(x_mm, y_mm, angle):
    """Envoie x_mm, y_mm (mm) et angle (degrés) en 3 entiers signés 32 bits big-endian.

    Format struct '>iii', soit 12 octets. angle doit être un entier, sinon
    struct.pack échoue et la connexion est rouverte.
    """
    global tcp_socket
    try:
        if tcp_socket is None:
            tcp_connect()
        if tcp_socket:
            print(f"x_mm: {int(x_mm)}")
            print(f"y_mm: {int(y_mm)}")
            print(f"angle: {angle}")
            data = struct.pack('>iii', int(x_mm), int(y_mm), angle)
            tcp_socket.sendall(data)
    except Exception as e:
        print(f"[TCP] Erreur envoi1 : {e} — reconnexion...")
        tcp_socket = None
        tcp_connect()


# Active la liaison TCP ; aucun envoi n'a lieu tant que tcp_send_position est commenté dans main()
reseau2 = True
TCP_HOST = "192.168.1.3"
TCP_PORT = 80
tcp_socket = None  # socket persistante, None tant qu'elle n'est pas connectée

# ─── Géométrie et calibration ───
# Valeurs mesurées sur le montage (voir « Dimensions piste et accessoires.txt »).
# Les longueurs sont en pixels de l'image redressée, sauf mention contraire.

# Marge latérale entre le bord de l'image et la piste
variables_globales.border_size = 400
# Marge au-dessus des balises du haut, pour voir au-delà de la table
variables_globales.border_size_vert = 300
# Largeur entre les balises du bas
variables_globales.max_width = 800
# Hauteur de la cible ArUco sur le robot, en mm
variables_globales.hrobot = 60
# Hauteur de la caméra au-dessus de la table, en mm (1640 mm dans l'ancienne calibration)
variables_globales.camera = 1010
# Hauteur entre les balises, proportionnelle à max_width (800 mm / 1800 mm réels)
variables_globales.max_height = int((variables_globales.max_width * 800) / 1800)  # environ 355 px
# Conversion px -> mm : 1800 mm pour 800 px entre les balises du bas.
# Valeurs arrondies : la piste mesure 1850 x 860 mm entre les centres des balises.
variables_globales.coef_red = 1800 / 800  # mm par pixel

# Instant de démarrage. La condition start_time < current_time, utilisée dans main(),
# est donc toujours vraie : c'est une garde sans effet.
start_time = time.time()
# Dictionnaire des balises de la table (IDs 20 à 23)
desired_aruco_dictionary1 = "DICT_4X4_50"
start_time = time.time()
# Dictionnaire des balises du robot. main() utilise dictionary1 pour les deux.
desired_aruco_dictionary2 = "DICT_4X4_50"

# Dictionnaires ArUco disponibles dans OpenCV, indexés par leur nom
ARUCO_DICT = {
  "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
  "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
  "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
  "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
  "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
  "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
  "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
  "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,
  "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
  "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
  "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
  "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
  "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
  "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
  "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
  "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
  "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL
}


# ─── Détection ───

def get_markers(vid_frame, aruco_dictionary, aruco_parameters):
    """Détecte les balises ArUco présentes dans vid_frame.

    Retour : (bboxes, ids_sorted). bboxes contient les coins de chaque balise.
    ids_sorted contient les identifiants dans l'ordre de détection (non triés),
    sous forme de scalaires numpy (np.int32). Si aucune balise n'est trouvée,
    ids_sorted vaut None. Le détecteur est recréé à chaque appel.
    """
    detector = cv2.aruco.ArucoDetector(aruco_dictionary, aruco_parameters)
    bboxes, ids, rejected = detector.detectMarkers(vid_frame)
    if ids is not None:
        ids_sorted = []
        for id_number in ids:
            ids_sorted.append(id_number)
    else:
        ids_sorted = ids
    return bboxes, ids_sorted


# ─── État initial ───
# Coins de départ de la table. Ils sont remplacés dès que les balises sont vues.
init_loc_1 = [10, 400]
init_loc_2 = [400, 400]
init_loc_3 = [400, 10]
init_loc_4 = [10, 10]
# Coins 1 à 4 de la table, mis à jour par main()
current_square_points = [init_loc_1, init_loc_2, init_loc_3, init_loc_4]
# Dernière position connue du robot, sous la forme [[x, y]]
current_center_corner = [[0, 0]]
# ID de la balise du robot
robot_id = 10

# Correspondance ID de balise de la table -> numéro de coin (1 à 4).
# Ordre supposé : 1 bas-gauche, 2 haut-gauche, 3 haut-droit, 4 bas-droit
# (d'après l'ancien commentaire, à vérifier avec « Dimensions piste et accessoires.txt »).
table_ids = {21: 1, 23: 2, 22: 3, 20: 4}
# Si True, un coin caché est remplacé par sa dernière position connue
marker_location_hold = True

# ─── Connexion Redis ───
# Le client est créé à l'import, mais la connexion réelle n'a lieu qu'au premier appel (r.set).
# Sans serveur sur localhost:6379, l'erreur apparaît au premier frame où le robot est vu.
if reseau1:
    redis_host = "localhost"
    redis_port = 6379
    redis_db = 0

    redis_client = redis.StrictRedis(host=redis_host, port=redis_port, db=redis_db, decode_responses=True)


# ─── Calculs géométriques ───

def camera_compensation(x_coordinate, y_coordinate):
    """Corrige la position d'un point de l'image redressée pour la hauteur de la cible.

    La cible est posée à hrobot au-dessus de la table : elle apparaît décalée
    par rapport à sa position au sol. La correction rapproche le point du point
    d'aplomb de la caméra (x_camera, y_camera) d'une fraction hrobot / camera,
    par un calcul de triangles semblables.

    Retour : (x, y) en pixels, entiers.

    Modèle à reprendre (ancien commentaire « fonction à reprendre »).
    """
    # Hauteurs converties de mm en pixels
    h_foam = variables_globales.hrobot / variables_globales.coef_red
    h_camera = variables_globales.camera / variables_globales.coef_red
    # Point d'aplomb de la caméra dans le repère de l'image redressée.
    # Décalages mesurés (-40 mm en X, 200 mm + 570 mm en Y) par rapport aux bords de la piste.
    x_camera = -40 / variables_globales.coef_red + variables_globales.max_width / 2 + variables_globales.border_size
    y_camera = 200 / variables_globales.coef_red + 570 / variables_globales.coef_red + variables_globales.max_height + variables_globales.border_size_vert
    print(f"xcam: {x_camera}")
    print(f"ycam: {y_camera}")

    x_cotangente = (x_camera - x_coordinate) / h_camera
    y_cotangente = (y_camera - y_coordinate) / h_camera

    x_correction = h_foam * x_cotangente
    y_correction = h_foam * y_cotangente

    x_compensated = x_coordinate + x_correction
    y_compensated = y_coordinate + y_correction
    return int(x_compensated), int(y_compensated)


def get_alpha(alpha, x_vect, y_vect):
    """Renvoie l'angle du vecteur (x_vect, y_vect) en degrés, entre 0 et 360.

    Repère image : Y vers le bas. Vecteur nul : renvoie -1.
    Si le vecteur est horizontal (y_vect == 0), alpha garde sa valeur d'entrée,
    au lieu de 0° ou 180°. C'est un bug connu, non corrigé.
    """
    if x_vect > 0:
        if y_vect > 0:
            alpha = (math.atan2(y_vect, x_vect) * 180 / math.pi)
        elif y_vect < 0:
            alpha = 270 + (math.atan2(x_vect, -y_vect) * 180 / math.pi)

    elif x_vect < 0:
        if y_vect > 0:
            alpha = 90 + (math.atan2(-x_vect, y_vect) * 180 / math.pi)
        elif y_vect < 0:
            alpha = 180 + (math.atan2(-y_vect, -x_vect) * 180 / math.pi)

    elif x_vect == 0:
        if y_vect == 0:
            alpha = -1  # vecteur nul : pas d'orientation
        elif y_vect > 0:
            alpha = 90
        elif y_vect < 0:
            alpha = 270

    # Branche inatteignable : le cas x_vect == 0 est traité au-dessus
    elif y_vect == 0:
        if x_vect == 0:
            alpha = -1
        elif x_vect > 0:
            alpha = 0
        elif x_vect < 0:
            alpha = 180

    return alpha


# ─── Boucle principale ───

def main():
    """Lit la caméra en boucle, suit le robot et écrit sa position dans Redis.

    Quitte avec la touche q. Retourne center_corner, le centre du robot sous la forme [[x, y]].
    ATTENTION : si le robot n'a jamais été vu, center_corner n'est pas défini et le return lève NameError.
    """
    print(__file__)
    current_time1 = time.time()  # instant de départ, utilisé seulement par un print commenté

    # Dictionnaires et paramètres de détection
    print(f"[INFO] detecting '{desired_aruco_dictionary1}' markers...")
    this_aruco_dictionary1 = cv2.aruco.getPredefinedDictionary(ARUCO_DICT[desired_aruco_dictionary1])
    this_aruco_parameters1 = cv2.aruco.DetectorParameters()
    # Dictionnaire du robot : le même que celui de la table
    this_aruco_dictionary2 = cv2.aruco.getPredefinedDictionary(ARUCO_DICT[desired_aruco_dictionary1])
    this_aruco_parameters2 = cv2.aruco.DetectorParameters()

    # Dernière détection du robot, None tant qu'il n'a pas été vu
    left_corner_foam = None
    corner_id_foam = None

    # Source vidéo : caméra d'index 1. Pour rejouer un enregistrement, utiliser cv2.VideoCapture(<chemin du fichier>).
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera")

    # Coins utilisés pour le redressement. Alias de current_square_points : les deux listes sont liées.
    square_points = current_square_points
    while cap.isOpened():
        current_time = time.time()
        # Demande la résolution 1920x1080 à chaque frame (effective seulement si la caméra la supporte)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Détection des balises de la table
        markers, ids = get_markers(frame, this_aruco_dictionary1, this_aruco_parameters1)

        # Copie de la frame sans dessins, utilisée pour le redressement
        frame_clean = frame.copy()

        # Coins 0 et 1 de chaque balise (premier et deuxième coins donnés par OpenCV)
        left_corners, corner_ids = get_marker_coordinates(markers, ids, 0)
        right_corners, corner_ids = get_marker_coordinates(markers, ids, 1)

        # Mémorisation : met à jour les coins vus et garde les anciens pour les balises cachées.
        # Ensuite les 4 coins sont toujours fournis, dans l'ordre 1 à 4.
        if marker_location_hold == True:
            if corner_ids is not None:
                count = 0
                for marker_id in corner_ids:
                    if marker_id in table_ids:
                        current_square_points[table_ids[marker_id] - 1] = left_corners[count]
                    count = count + 1
            left_corners = current_square_points
            corner_ids = [1, 2, 3, 4]

        # Contours des balises détectées, sur la frame d'origine
        cv2.aruco.drawDetectedMarkers(frame, markers)
        # Dessins de debug (condition toujours vraie, voir start_time)
        if start_time < current_time:
            draw_corners(frame, left_corners)
            draw_corners(frame, right_corners)
            draw_numbers(frame, left_corners, corner_ids)
            show_spec(frame, left_corners)

        # Quadrilatère de la table, en surimpression
        frame_with_square, square_found = draw_field(frame, left_corners, corner_ids)

        # 2. Redressement de l'image, puis recherche du robot dans l'image redressée
        if start_time < current_time:
            # Utilise les derniers coins valides si la table n'est pas complète.
            # Avec marker_location_hold, square_found est toujours vrai.
            if square_found:
                square_points = left_corners

            img_wrapped = four_point_transform(frame_clean, np.array(square_points))

            height, width, _ = img_wrapped.shape
            marker_foam, ids_foam = get_markers(img_wrapped, this_aruco_dictionary2, this_aruco_parameters2)

            if ids_foam is not None and robot_id in ids_foam:
                left_corner_foam, corner_id_foam = get_marker_coordinates(marker_foam, ids_foam, 0)
                center_corner = get_marker_center_foam([marker_foam[ids_foam.index(robot_id)]])

                # Affichage de debug : coins bruts de la balise du robot
                print("coins aruco robot ", marker_foam[ids_foam.index(robot_id)])
                print("x1=", marker_foam[ids_foam.index(robot_id)][0][0][0])
                print("y1=", marker_foam[ids_foam.index(robot_id)][0][0][1])
                print("x2=", marker_foam[ids_foam.index(robot_id)][0][1][0])
                print("y2=", marker_foam[ids_foam.index(robot_id)][0][1][1])
                print("x3=", marker_foam[ids_foam.index(robot_id)][0][2][0])
                print("y3=", marker_foam[ids_foam.index(robot_id)][0][2][1])
                print("x4=", marker_foam[ids_foam.index(robot_id)][0][3][0])
                print("y4=", marker_foam[ids_foam.index(robot_id)][0][3][1])

                # Vecteur direction : du milieu du bord gauche (coins 0 et 3) vers le milieu du bord droit (coins 1 et 2)
                xa = (marker_foam[ids_foam.index(robot_id)][0][0][0] + marker_foam[ids_foam.index(robot_id)][0][3][0]) / 2
                ya = (marker_foam[ids_foam.index(robot_id)][0][0][1] + marker_foam[ids_foam.index(robot_id)][0][3][1]) / 2
                xb = (marker_foam[ids_foam.index(robot_id)][0][1][0] + marker_foam[ids_foam.index(robot_id)][0][2][0]) / 2
                yb = (marker_foam[ids_foam.index(robot_id)][0][1][1] + marker_foam[ids_foam.index(robot_id)][0][2][1]) / 2
                print("xa=", xa)
                print("ya=", ya)
                print("xb=", xb)
                print("yb=", yb)

                # Compensation de hauteur sur les deux extrémités du vecteur
                xa_cor, ya_cor = camera_compensation(xa, ya)
                xb_cor, yb_cor = camera_compensation(xb, yb)
                print("xacor=", xa_cor)
                print("yacor=", ya_cor)
                print("xbcor=", xb_cor)
                print("ybcor=", yb_cor)

                x_vect = xb_cor - xa_cor
                y_vect = yb_cor - ya_cor
                print("Xvect=", x_vect)
                print("Yvect=", y_vect)

                # Angle du vecteur direction, en degrés
                alpha = 0
                alpha = int(get_alpha(alpha, x_vect, y_vect))
                print("centercorner ", center_corner)

            # ATTENTION : corner_id_foam n'est jamais remis à None. Une fois le robot vu, ce bloc
            # s'exécute aussi sur les frames suivantes, avec les dernières valeurs connues
            # (center_corner, alpha, xa_cor, ...) : la position est alors figée, pas réellement suivie.
            if corner_id_foam is not None:
                # Ces deux lignes ne changent rien : la valeur est recopiée sur elle-même
                if marker_location_hold == True:
                    current_center_corner[0] = center_corner[0]
                    center_corner[0] = current_center_corner[0]

                draw_corners(img_wrapped, center_corner)

                # Croix rouge sur le centre du robot, avant compensation
                img_wrapped = cv2.line(img_wrapped, (center_corner[0][0], 0), (center_corner[0][0], height), (0, 0, 255), 2)
                img_wrapped = cv2.line(img_wrapped, (0, (center_corner[0][1])), (width, (center_corner[0][1])), (0, 0, 255), 2)

                # Vecteurs a (bleu) et b (magenta), tracés depuis l'origine de l'image (debug)
                img_wrapped = cv2.line(img_wrapped, (0, 0), (xa_cor, ya_cor), (255, 0, 0), 2)
                img_wrapped = cv2.line(img_wrapped, (0, 0), (xb_cor, yb_cor), (255, 0, 255), 2)
                draw_numbers(img_wrapped, left_corner_foam, corner_id_foam)
                # Affichage intermédiaire de l'image redressée
                cv2.imshow('img_wrapped', img_wrapped)
                cv2.imshow('frame_with_square', frame_with_square)

                # Coordonnées du robot dans l'image redressée, en pixels, avant compensation
                x_coordinate = center_corner[0][0]
                y_coordinate = center_corner[0][1]

                # Compensation de hauteur, puis conversion en entiers
                x_coordinate_comp, y_coordinate_comp = camera_compensation(x_coordinate, y_coordinate)
                x_coord_pixel = int(x_coordinate_comp)
                y_coord_pixel = int(y_coordinate_comp)

                # Passage au repère de la piste : on retire le décalage (287 px en X, 186 px en Y)
                # entre le bord de l'image redressée et le coin haut-gauche de la piste, puis conversion en mm.
                x_coord_mm = variables_globales.coef_red * (x_coord_pixel - 287)
                y_coord_mm = variables_globales.coef_red * (y_coord_pixel - 186)

                # Croix verte sur le centre du robot, après compensation
                img_wrapped = cv2.line(img_wrapped, (x_coordinate_comp, 0), (x_coordinate_comp, height), (0, 255, 0), 2)
                img_wrapped = cv2.line(img_wrapped, (0, y_coordinate_comp), (width, y_coordinate_comp), (0, 255, 0), 2)

                # Vecteur direction a -> b après compensation, puis copie du même vecteur en (100, 100) pour lecture
                img_wrapped = cv2.line(img_wrapped, (xa_cor, ya_cor), (xb_cor, yb_cor), (255, 0, 0), 2)
                img_wrapped = cv2.line(img_wrapped, (100, 100), (100 + x_vect, 100 + y_vect), (255, 0, 255), 2)

                # Axes de la piste depuis l'origine (287, 186) : Y de 186 à 333 px, X de 287 à 400 px
                img_wrapped = cv2.line(img_wrapped, (287, 186), (287, 333), (255, 0, 0), 2)
                img_wrapped = cv2.line(img_wrapped, (287, 186), (400, 186), (255, 0, 0), 2)

                # Affichage de debug avec un autre décalage (326, 217) que l'origine ci-dessus : à ignorer ou supprimer
                print("Xrobot ", center_corner[0][0] - 326)
                print("Yrobot ", center_corner[0][1] - 217)

                # Coordonnées (mm) et direction (degrés) affichées sur l'image
                cv2.putText(img_wrapped, format(int(x_coord_mm)), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img_wrapped, format(int(y_coord_mm)), (130, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img_wrapped, format(alpha), (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                if reseau1:
                    # Position du robot, puis cible fixe (800, 800) mm et direction 0
                    redis_client.set('robot_x', x_coord_mm)
                    redis_client.set('robot_y', y_coord_mm)
                    redis_client.set('robot_direction', alpha)

                    redis_client.set('target_x', 800)
                    redis_client.set('target_y', 800)
                    redis_client.set('target_direction', 0)
                    # Cercle bleu à la cible. Conversion mm -> px avec 2.151, qui n'est pas coef_red (1800 / 800 = 2.25) : à harmoniser
                    cv2.circle(img_wrapped, center=(287 + int((800 / 2.151)), 186 + int((800 / 2.151))), radius=5, color=(255, 0, 0), thickness=-1)

                if reseau2:
                    # Envoi TCP désactivé (tcp_send_position est commenté) : affichage seulement
                    print("x_coordmm ", x_coord_mm)
                    print("y_coordmm ", y_coord_mm)
                    print("direction ", alpha)
                # Noms des axes X, Y et de l'origine 0
                cv2.putText(img_wrapped, 'X', (410, 153), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.putText(img_wrapped, 'Y', (153, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.putText(img_wrapped, '0', (190, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # Affichage de l'image redressée et de la frame d'origine
        cv2.imshow('img_wrapped', img_wrapped)
        cv2.imshow('frame', frame)

        # Quitte avec la touche q (waitKey attend 1 ms)
        if cv2.waitKey(1) == ord('q'):
            break

    # Libère la caméra et ferme les fenêtres
    cap.release()
    cv2.destroyAllWindows()
    return center_corner


if __name__ == '__main__':
    # Bloc vide : la connexion TCP au démarrage est désactivée (tcp_connect() est commenté)
    if reseau2:
        pass
    # Centre du robot retourné par main(). Il n'est pas utilisé ensuite.
    foam_center = main()
