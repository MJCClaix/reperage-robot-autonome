"""
Variables partagées entre les modules du projet.

Elles sont initialisées à 0 ici, puis affectées par aruco_detection.py au
chargement du module. aruco_detection_definitions.py les lit à chaque appel
de ses fonctions de transformation.
"""

# ─── Géométrie de l'image redressée (pixels) ───
border_size = 0       # marge latérale de chaque côté de la piste
border_size_vert = 0  # marge au-dessus des balises du haut
max_width = 0          # largeur entre les balises du bas
max_height = 0         # hauteur entre les balises du bas et du haut

# ─── Calibration (mm) ───
coef_red = 0  # mm par pixel
camera = 0    # hauteur de la caméra au-dessus de la table
hrobot = 0    # hauteur de la cible ArUco posée sur le robot
