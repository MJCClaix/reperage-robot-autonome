"""Ouverture et lecture de la caméra."""
import threading

import cv2
import numpy as np

from reperage_robot_autonome.config_manager import CameraConfig


def open_camera(config: CameraConfig) -> cv2.VideoCapture:
    """Ouvre la caméra avec l'index et la résolution de configs.yml. Lève RuntimeError si elle est inaccessible.

    Pour rejouer un enregistrement, utiliser cv2.VideoCapture(<chemin du fichier>).
    """
    cap = cv2.VideoCapture(config.index)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width_px)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height_px)
    # Buffer réduit à 1 image pour limiter la latence (pris en charge selon le backend de la caméra)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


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
