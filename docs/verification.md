# Vérifier Studio et les résultats publiés

Exécuter les commandes depuis la racine du dépôt. Sous Windows, utiliser Python 3.11, Node.js et Edge. Pour la démonstration, seuls les [poids de V2.1](../models/releases/v2.1/release.json) sont nécessaires. La procédure suivante utilise l’environnement virtuel du projet. Au préalable, récupérer les poids depuis la racine avec `git lfs pull --include="models/releases/v2.1/best.pt" --exclude=""`.

## Tests scientifiques et services

```powershell
if (!(Test-Path .venv\Scripts\python.exe)) { py -3.11 -m venv .venv }
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-ci.txt -r app/requirements.txt
& $python -m pip check
& $python -m ruff check .
& $python -m pytest -q -rs tests app/tests --ignore=app/tests/test_live.py
```

Les contrôles de calcul CUDA exigent un GPU compatible. Le test facultatif `tests/test_real_model.py` nécessite la matérialisation des fichiers Potsdam et la variable `POTSDAM_MODEL_INTEGRATION=1`. Il vérifie les dimensions et valeurs d’un lot de validation. Les tests scientifiques de base utilisent des exemples réduits.

## Interface et API

```powershell
npm.cmd ci --prefix app/frontend
npm.cmd --prefix app/frontend run build
npm.cmd --prefix app/frontend test
```

Playwright démarre son propre serveur sur le port 18765. Pour les [tests HTTP](../app/tests/test_live.py), lancer ensuite une instance native isolée dans un premier terminal. Ces tests remplacent l’image active et observent la mémoire du processus Python.

```powershell
.\Start-Studio.ps1 -Port 18783
```

Dans un deuxième terminal à la racine du dépôt, exécuter le bloc suivant, puis arrêter le premier serveur avec Ctrl+C.

```powershell
$env:STUDIO_TEST_PORT = "18783"
.\.venv\Scripts\python.exe -m pytest -q app/tests/test_live.py
```

## Contrôle du conteneur

Pour cette vérification, utiliser un projet Compose distinct avec un port libre. Le [test du conteneur](../app/tests/container_smoke.py) attend une instance neuve, avant tout chargement d’image. Il contrôle les téléchargements, l’empreinte du modèle, la prédiction, le placement et la visibilité.

```powershell
$env:STUDIO_PORT = "18782"
docker compose -p studio-verification up --build -d --wait --wait-timeout 150
.\.venv\Scripts\python.exe app/tests/container_smoke.py
docker compose -p studio-verification down
Remove-Item Env:STUDIO_PORT
```

## Repères de comparaison avec V3.0.7

Sur la [tuile publique 6_10](../app/assets/demo.json) de 512 × 512 pixels, les sorties de référence avec les paramètres par défaut sont les suivantes.

| Contrôle | Résultat attendu |
|---|---|
| Bâtiments, végétation et surfaces revêtues | 109 934, 26 738 et 125 472 pixels |
| Indice pondéré global | 46,02 % |
| Toiture retenue | (212, 214) |
| Rayons libres au départ de cette toiture | 63,23 % des cibles évaluées |
| Rayons libres au départ de (308, 190) | 25,29 % des cibles évaluées |
| Trajet de (308, 190) vers (373, 220) | Première obstruction en (370, 219) |

Ces valeurs vérifient le fonctionnement du démonstrateur. Pour les performances de segmentation, consulter les [mesures sur les scènes de test](../experiments/v2.1/test/metrics.json).
