# Repérage du robot autonome

Suivi d'un robot sur une piste de 3000 × 2000 mm à l'aide de balises ArUco. Une caméra
fixe au-dessus de la table repère 4 balises de coin (IDs 20 à 23) et une balise posée sur le
robot (ID 10). L'image est redressée pour obtenir une vue de dessus de la piste, puis la position
(mm) et l'orientation (degrés) du robot sont écrites dans Redis.

## Prérequis

- Python 3.14 et [uv](https://docs.astral.sh/uv/).
- Une caméra accessible par OpenCV (index défini dans `configs/configs.yml`).
- Un serveur Redis accessible (par défaut `localhost:6379`, base 1).
- Les 4 balises de table et la balise du robot imprimées avec le dictionnaire `DICT_4X4_50`.

## Installation

```bash
uv sync
```

## Lancement

Depuis la racine du projet :

```bash
uv run -m reperage_robot_autonome.main
```

Une fenêtre affiche l'image redressée. Quitter avec la touche `q`.

## Sorties Redis

| Clé | Contenu |
|-----|---------|
| `robot_x`, `robot_y` | position du robot en mm, origine au coin haut-gauche de la piste |
| `robot_direction` | orientation du robot en degrés (0 à 360, flottant). Clé supprimée si l'orientation n'est pas calculable |
| `target_x`, `target_y` | position de la cible en mm (800, 800) |
| `target_direction` | direction de la cible (0) |

Les valeurs du robot ne sont écrites que lorsque la balise du robot est vue.

## Configuration

Les paramètres sont dans le dossier `configs/` :

- `configs.yml` : connexion Redis et caméra (index, résolution).
- `calibration.yml` : dimensions de la piste, marges, position et hauteur de la caméra, hauteur de la cible, balise d'origine.
- `constants.yml` : identifiants des balises, direction de la cible, taille de la zone de recherche du robot et paramètres d'affichage.

Les quatre balises de table doivent être visibles ensemble dans les 15 secondes qui suivent l'ouverture de la caméra : le programme s'arrête sinon, en indiquant les IDs manquants.

La calibration correspond à une installation précise. Pour une autre installation, il faut
recalibrer en mesurant les distances réelles (voir `Dimensions piste et accessoires.txt`).

## Structure

```
configs/                       fichiers de configuration (YAML)
src/reperage_robot_autonome/
    main.py                    programme principal (options, boucle caméra)
    camera.py                  ouverture et lecture de la caméra
    markers.py                 détection des balises ArUco
    table.py                   balises de la table et géométrie de l'image redressée
    robot.py                   recherche du robot, calcul de sa position et de son orientation
    display.py                 fenêtres et dessins OpenCV
    network.py                 envoi des positions vers Redis
    config_manager.py          modèles de configuration (pydantic)
    paths.py                   chemins d'accès (dossier configs/)
```

## Mode debug

L'option `--debug` affiche les valeurs intermédiaires dans la console :

```
uv run -m reperage_robot_autonome.main --debug
```

L'option `--headless` désactive tout affichage OpenCV (le programme s'arrête avec Ctrl+C).
Il passe aussi en headless automatiquement si aucun écran n'est détecté.
