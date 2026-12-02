# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commandes

- Projet géré avec `uv` (Python 3.14, voir `.python-version` et `pyproject.toml`). Installer / synchroniser l'environnement : `uv sync`. Lancer du code uniquement via `uv run ...` (pas de Python système).
- Lancer la détection (boucle caméra + affichage OpenCV, quitter avec `q`) : `uv run python src/reperage_robot_autonome/aruco_detection.py`. C'est le vrai programme ; le script `reperage-robot-autonome` de `pyproject.toml` pointe sur `__init__.py:main`, qui ne fait qu'un `print`.
- Pas de tests ni de linter configurés dans le dépôt : aucune commande de test à lancer. (Un dossier `.ruff_cache` existe, mais aucune config ruff n'est versionnée.)

## Prérequis d'exécution (matériel / services)

- Caméra : `cv2.VideoCapture(1)` (index codé en dur), résolution demandée 1920x1080. Sans caméra, le programme affiche `Cannot open camera` et sort.
- Redis : `reseau1 = True` par défaut, donc `r.set(...)` est appelé à chaque frame où le robot est trouvé. Sans serveur Redis sur `localhost:6379`, le programme plante à ce moment-là.
- TCP vers `192.168.1.3:80` : le code existe (`tcp_connect`, `tcp_send_position`) mais est désactivé (`reseau2` ne fait que `pass`, appels commentés).

## Architecture

Le programme tient entièrement dans `main()` de `aruco_detection.py`, qui traite chaque frame ainsi :

1. **Détection des balises de table** (dictionnaire `DICT_4X4_50`) : IDs 20 à 23, mappées sur les coins 1 à 4 via `table_ids` (21→1, 23→2, 22→3, 20→4). Les coins sont mémorisés dans `current_square_points` : si une balise est cachée, la dernière position connue est gardée (`marker_location_hold`).
2. **Redressement de perspective** : `four_point_transform` (dans `aruco_detection_definitions.py`) projette le quadrilatère des 4 balises sur un rectangle. Ses dimensions viennent de `variables_globales`.
3. **Détection du robot** (ID 10) dans l'image redressée. Position = centre du marqueur. Orientation = vecteur allant du milieu du bord gauche (coins 0–3) vers le milieu du bord droit (coins 1–2), converti en degrés par `get_alpha`.
4. **Compensation de parallaxe** `camera_compensation` : le marqueur est posé en hauteur (`target_height_mm`), donc sa projection est décalée par rapport au sol. La correction utilise des triangles semblables avec la hauteur de la caméra (`camera`).
5. **Conversion pixels → mm** : `mm_per_px` (1800/800 mm par pixel), puis soustraction de l'origine `ORIGIN_X, ORIGIN_Y` (calculée à partir de (287, 186) px et des marges, voir `aruco_detection.py`) pour placer l'origine dans le coin haut-gauche de la piste.
6. **Sortie** : écriture dans Redis (`robot_x`, `robot_y`, `robot_direction`, et `target_x/y/direction` fixés à 800/800/0).

Modules :
- `aruco_detection.py` : script principal. Il définit au niveau module les paramètres de calibration et les connexions, puis contient `main()`, `camera_compensation` et `get_alpha`.
- `aruco_detection_definitions.py` : primitives OpenCV (lecture des coins, centre, dessin, transformation de perspective). Importé avec `from ... import *`.
- `configs/configs.yml` (modèles dans `config_manager.py`) : configuration du projet, dont la section `calibration` (marges, largeur de la piste, distances réelles, hauteurs caméra et robot). C'est la source des valeurs à modifier.
- `variables_globales.py` : état partagé. `aruco_detection.py` y copie les valeurs de `calibration` au chargement du module, et `aruco_detection_definitions.py` les lit à l'appel des fonctions.

## Pièges

- **Imports plats** : les modules s'importent entre eux par leur nom simple (`import variables_globales`, `from aruco_detection_definitions import *`). Ils ne fonctionnent que si le dossier `src/reperage_robot_autonome/` est dans `sys.path`, donc lancer le fichier directement. Un `from reperage_robot_autonome import ...` échouera.
- **Calibration figée** : les valeurs de la section `calibration` de `configs/configs.yml` correspondent à une installation précise (piste 3000x2000 mm, caméra à une hauteur donnée). Ne pas les modifier sans recalibrer en mesurant ; les positions des balises sont dans `Dimensions piste et accessoires.txt`. L'origine `(287, 186)` et les marges de référence `400 / 300` restent en dur dans `aruco_detection.py` (`ORIGIN_X`, `ORIGIN_Y`).
- **Bugs connus** (documentés dans les docstrings) : `get_alpha` renvoie 0 pour un vecteur horizontal vers la gauche (au lieu de 180) ; `center_corner` n'existe pas si le robot n'a jamais été vu ; une fois vu, le robot n'est plus réellement suivi (valeurs figées).
- **Documentation obsolète** : le `README.md` mentionne `Aruco_detection_V2` et `braccio_control_python.py`, qui n'existent pas dans le dépôt. Il décrit un bras Braccio, alors que le code actuel ne contrôle pas de bras.
- **Code de mise au point** : beaucoup de `print` de debug et de `cv2.imshow`, et les appels réseau sont désactivés ou commentés. Les commentaires et docstrings sont en français, à conserver.
