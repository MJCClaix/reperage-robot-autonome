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

Lancer en module depuis la racine du projet :
    uv run -m reperage_robot_autonome.main

Options en ligne de commande : --debug (prints de debug) et --headless (pas d'affichage OpenCV).
"""
import argparse
import time

import cv2

from reperage_robot_autonome.camera import LatestFrameReader, open_camera
from reperage_robot_autonome.config_manager import Config
from reperage_robot_autonome.display import open_window, show_frame
from reperage_robot_autonome.markers import create_detector
from reperage_robot_autonome.network import RedisClient
from reperage_robot_autonome.paths import get_config_dir
from reperage_robot_autonome.robot import RobotPose, compute_pose, find_robot
from reperage_robot_autonome.table import build_table, find_table_markers


def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande : --debug (prints de debug), --headless (pas d'affichage)."""
    parser = argparse.ArgumentParser(description="Suivi du robot sur la piste par balises ArUco.")
    parser.add_argument("--debug", action="store_true", help="affiche les prints de debug")
    parser.add_argument("--headless", action="store_true", help="n'affiche rien avec OpenCV")
    return parser.parse_args()


def main() -> None:
    """Lit la caméra en boucle, suit le robot et écrit sa position dans Redis.

    Quitte avec la touche q. En mode headless (option --headless, ou aucun écran détecté),
    rien n'est affiché : le programme tourne jusqu'à la fin de la caméra (Ctrl+C pour arrêter).
    """
    args = parse_args()
    config = Config.load(get_config_dir())
    redis_client = RedisClient(config.redis)
    detector = create_detector()
    display = not args.headless and open_window()
    if not display:
        print("Mode headless : pas d'affichage OpenCV. Arrêt avec Ctrl+C.")

    cap = open_camera(config.camera)
    table = build_table(find_table_markers(cap, detector, config.constants.table_ids), config)
    if args.debug:
        print("position de la caméra (px) ", table.camera_px)

    # Cible fixe, envoyée à Redis avec la position du robot
    target = config.calibration.target_position_mm
    target_state = (target.x, target.y, config.constants.target_direction)

    pose: RobotPose | None = None
    last_sent: tuple[float, float, float | None] | None = None
    previous_frame_time = time.perf_counter()
    reader = LatestFrameReader(cap)
    while (frame := reader.read()) is not None:
        frame_time = time.perf_counter()
        fps = 1 / (frame_time - previous_frame_time)
        previous_frame_time = frame_time

        # Recherche près de la position précédente, puis dans toute l'image
        corners = find_robot(frame, table, detector, config.constants, pose)
        pose = None if corners is None else compute_pose(corners, table)

        if pose is not None:
            if args.debug:
                print("robot found, corners ", pose.corners_px)
            # Envoyé seulement quand la position ou l'orientation a changé depuis le dernier envoi
            robot_state = (pose.x_mm, pose.y_mm, pose.direction)
            if robot_state != last_sent:
                redis_client.send(robot_state, target_state)
                last_sent = robot_state

        if display and not show_frame(frame, table, pose, config, fps):
            break

    # Libère la caméra et ferme les fenêtres
    reader.stop()
    cap.release()
    if display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
