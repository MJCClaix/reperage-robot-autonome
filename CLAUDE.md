# CLAUDE.md

Guide pour Claude Code (claude.ai/code) dans ce dépôt.

## Commandes

- Projet géré avec `uv` (Python 3.14, voir `.python-version` et `pyproject.toml`). Installer / synchroniser l'environnement : `uv sync`. Lancer du code uniquement via `uv run ...` (pas de Python système).
- Depuis WSL, ne pas lancer Python directement : passer par PowerShell (`powershell.exe -Command "cd '<chemin Windows>'; uv run ..."`), voir la mémoire utilisateur.
- Lancer la détection (boucle caméra + affichage OpenCV, quitter avec `q`) : `uv run python src/reperage_robot_autonome/aruco_detection.py`. C'est le vrai programme. Le script `reperage-robot-autonome` de `pyproject.toml` pointe sur `__init__.py:main`, qui est un `print` de template et ne sert à rien.
- Pas de tests ni de linter configurés. Aucune commande de test à lancer.
- Git : branche de travail `timeo`, remote `origin`. Quand l'utilisateur demande un commit, pousser aussi (voir les règles globales).

## Prérequis d'exécution (matériel / services)

- Caméra : index et résolution demandée dans `configs/configs.yml` (section `camera`, index 1, 1920x1080). Sans caméra, le programme lève `RuntimeError("Cannot open camera")`.
- Écran : la fenêtre `img_wrapped` prend la taille de l'écran principal, lue avec `screeninfo` (`get_monitors()`, premier écran marqué principal, sinon le premier). Si `get_monitors()` lève `ScreenInfoError` ou ne renvoie rien, le programme passe en mode headless et le signale par un print. En mode headless, aucune fenêtre n'est ouverte et le programme s'arrête avec Ctrl+C (pas de `q`). L'option `--headless` force ce mode.
- Redis : host, port et db dans `configs/configs.yml` (section `redis`, par défaut `localhost:6379`, db 1). `RedisClient.send` envoie les clés dans un pipeline transactionnel à chaque frame où le robot est vu. Sans serveur Redis, le programme plante à ce moment-là.
- Aucune connexion TCP : le code TCP d'origine a été retiré.

## Architecture

`main()` dans `aruco_detection.py` traite chaque frame ainsi :

1. **Balises de table** (dictionnaire `DICT_4X4_50`) : IDs 20 à 23, mappés sur les coins 1 à 4 via `table_ids` (21→1, 23→2, 22→3, 20→4, dans `constants.yml`). Elles sont détectées **une seule fois**, sur la première image où les 4 sont visibles (`find_table_markers`), car elles ne bougent pas. Les premières images peuvent être noires (softcam avant le premier envoi du simulateur) : le programme réessaie pendant `TABLE_MARKERS_TIMEOUT` secondes, puis s'arrête avec une `RuntimeError` listant les IDs manquants.
2. **Redressement de perspective** : `build_perspective` (dans `aruco_detection_definitions.py`) calcule une seule fois la matrice qui projette le quadrilatère des 4 balises sur un rectangle. `apply_perspective` applique cette matrice. L'image entière n'est redressée que pour l'affichage ou pour une recherche complète du robot. Les dimensions viennent de la section `calibration` de `calibration.yml`.
3. **Détection du robot** (`find_robot`, ID `robot_id`, 10 dans `constants.yml`) dans l'image redressée, à chaque frame : le robot ne doit jamais être détecté avec retard. Seul un carré de `robot_search_size_px` autour de sa position précédente est redressé et analysé ; s'il n'y est pas (ou si sa position précédente est inconnue), toute l'image est analysée, sur la même frame. La détection est faite avant les dessins, qui modifient `frame`. Les coins des balises (robot et table) sont affinés sous le pixel (`CORNER_REFINE_SUBPIX`). Position = centre du marqueur (`get_marker_center_foam`). Orientation = vecteur du milieu du bord gauche (coins 0–3) vers le milieu du bord droit (coins 1–2), converti en degrés par `get_direction` (None si le vecteur est nul). Aucun arrondi n'est fait avant le calcul de l'angle.
4. **Compensation de parallaxe** `camera_compensation` : la cible est posée en hauteur (`robot.target_height_mm`), donc sa projection est décalée par rapport au sol. La correction utilise des triangles semblables avec la hauteur de la caméra (`camera.height_mm`) et son point d'aplomb `camera.position_mm`, donné dans le repère de la piste. La formule est exacte : une erreur de position vient de ces valeurs.
5. **Conversion pixels → mm** : `mm_per_px` = `real_width_mm / width_px` (1800/800 = 2.25 mm/px), puis soustraction de l'origine `origin_x, origin_y` (dans `Geometry`). L'origine n'est plus une constante : `find_origin_px` la calcule une fois dans `main()` à partir de la balise `origin_tag` (id 23) dans l'image redressée. Le centre de la balise est à `origin_tag.position_mm` du coin haut-gauche de la piste ; la demi-taille d'une balise (mesurée sur ses côtés, en px redressés) est retirée, car le point de référence est le coin inférieur droit.
6. **Sortie** : `redis_client.send` écrit `robot_x`, `robot_y`, `robot_direction`, et `target_x`, `target_y`, `target_direction` (cible = `target_position_mm`, direction = `target_direction`), dans un seul pipeline. Si la direction est None, la clé `robot_direction` est supprimée. Envoi seulement quand le robot est vu et que sa position ou son orientation a changé depuis le dernier envoi (`last_sent` dans `main()`).

Modules (`src/reperage_robot_autonome/`) :
- `aruco_detection.py` : script principal. Contient les constantes `WINDOW_FLAGS` et `TABLE_MARKERS_TIMEOUT`, la dataclass `Geometry`, `mm_per_px_of`, `build_geometry`, `get_markers`, `find_table_markers`, `find_robot`, `find_origin_px`, `camera_compensation`, `get_direction`, `imshow`, la classe `LatestFrameReader` (lecture caméra dans un thread), `parse_args` et `main()`. Les options `--debug` et `--headless` sont lues par `parse_args`. `main()` charge la configuration et calcule la géométrie : aucun calcul ni objet Pydantic n'est créé au niveau module.
- `aruco_detection_definitions.py` : dataclass Pydantic `ArucoMarker` (`id`, `bbox`) et primitives OpenCV (coins, centre, dessin, quadrilatère, transformation de perspective). Importé avec `from ... import *`.
- `config_manager.py` : modèles pydantic et `Config.load(config_dir)`, qui lit les trois fichiers YAML.
- `paths.py` : `get_config_dir()`, le dossier `configs/` à la racine du dépôt.
- `network.py` : `RedisClient`, wrapper de `redis` (`send` en pipeline, `close`). `close()` n'est pas encore appelé, c'est voulu.
- `__init__.py` : template, à ignorer.

Configuration (`configs/`) :
- `configs.yml` : Redis et caméra (index, résolution).
- `calibration.yml` : dimensions et positions de la piste, en mm et en pixels. C'est la source des valeurs à modifier pour la calibration.
- `constants.yml` : identifiant du robot, correspondance des balises de table, direction de la cible, longueur des axes affichés (`axis_length_px`), taille de la zone de recherche du robot (`robot_search_size_px`).

## Pièges

- **Imports plats** : les modules s'importent entre eux par leur nom simple (`from aruco_detection_definitions import *`). Ça ne marche que si `src/reperage_robot_autonome/` est dans `sys.path`, donc lancer le fichier directement. Un `from reperage_robot_autonome import ...` pour ces modules échouera. C'est à réorganiser plus tard.
- **Calibration figée** : les valeurs de `calibration.yml` correspondent à une installation précise (piste 3000x2000 mm, caméra du simulateur à 1200 mm de haut, en (1500, 2040)). Ne pas les modifier sans recalibrer en mesurant, et les remesurer pour la vraie caméra. Si la caméra change dans `scene_model.py` du simulateur, mettre à jour `camera`. `Dimensions piste et accessoires.txt` décrit l'installation du 09/07/25 (balises à 575/570, caméra à 1000 mm), différente.
- **Une seule échelle** : `mm_per_px` (2.25) sert aux coordonnées envoyées à Redis et à placer le cercle cible à l'écran (conversion mm → px inverse de celle des coordonnées). Il n'y a pas de facteur d'affichage séparé.
- **Valeur figée côté Redis** : quand le robot n'est pas vu, rien n'est envoyé, mais les clés gardent leur dernière valeur. Un contrôleur qui lit Redis voit donc la dernière position connue. Une direction absente (vecteur nul) n'a pas de valeur : la clé `robot_direction` est supprimée, il ne faut pas la lire comme un angle.
- **Pas d'arrondi** : positions et angles sont des flottants jusqu'à l'envoi à Redis. Les entiers ne servent qu'à l'affichage (cv2 attend des pixels entiers).
- **Typage** : `mypy` passe sur `aruco_detection.py`, `network.py`, `config_manager.py` et `paths.py` quand le dossier `src/reperage_robot_autonome` est dans `MYPYPATH` (à cause des imports plats). Pas de mypy configuré dans le dépôt.
- **Décalage de debug** : `(326, 217)` dans l'affichage de debug n'a rien à voir avec l'origine.
- **Prints et dessins de debug** : l'option `--debug` active les prints (passée en paramètre `debug` à `camera_compensation`). Les dessins de debug (vecteurs, repères, `frame_with_square`) sont toujours faits. Les commentaires et docstrings sont en français, à conserver.
- **Annotations** : toutes les fonctions des modules (`aruco_detection.py`, `aruco_detection_definitions.py`, `network.py`, `config_manager.py`, `paths.py`) sont annotées, y compris `-> None`. `send` accepte des floats, et `robot_direction` peut être `None`.
- **Positions d'affichage en dur** : les libellés X, Y et 0 sont placés par rapport à l'origine (décalages en dur dans `main()`, ex. `ox + 123`), et les textes de coordonnées (`10`, `40`, `130`, etc.) restent en dur dans le code.
