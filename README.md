# Segmentation d’images aériennes pour la planification 5G

**Oumnia ASRI EL KHOMSI · Master ISERT · 5G Planning Studio V3.0.7 · Modèle V2.1**

À partir d’une image aérienne, peut-on repérer les obstacles qui méritent une vérification sur le terrain avant de choisir un site d’antenne ? Ce projet étudie cette question en deux étapes.

1. **Le réseau de segmentation** attribue à chaque pixel une classe parmi trois. Sur les quatre scènes de test de Potsdam, il atteint une **mIoU de 80,8332 %**, contre 75,9281 % pour le modèle initial.
2. **Les méthodes de planification** exploitent le masque prédit pour décrire la densité des obstacles, examiner un trajet et proposer une toiture. La mIoU évalue uniquement la segmentation. Elle ne mesure ni le taux de couverture radio ni la qualité du site proposé.

Pour une première lecture, consulter [le déroulement du projet](app/assets/workflow.svg), [les résultats de test](experiments/v2.1/test/report.md) et [la démonstration dans Studio](#studio). Les [instructions de démarrage](#installation) permettent de reproduire la démonstration sur CPU sans télécharger le corpus.

![Du corpus annoté ou de l’image externe aux prédictions et aux analyses géométriques](app/assets/workflow.svg)

## Organisation du dépôt

Les répertoires sont présentés dans l’ordre de l’étude. Les scripts se lancent depuis la racine du dépôt.

```text
DL-OUMNIA-ISERT2/
├── dataset/Potsdam_Dataset/potsdamRGB/  Images et masques sources sous Git LFS
├── configs/                             Classes, partitions et paramètres d’apprentissage
├── data_pipeline/                       Lecture, conversion, découpage et augmentation
├── segmentation/                        Réseau, apprentissage, évaluation et inférence
├── scripts/                             Commandes des différentes étapes
├── notebooks/                           Expériences Colab, archives Kaggle et visualisation
├── models/releases/                     Poids publiés de V1 et V2.1
├── experiments/                         Historiques, rapports de test et comparaisons
├── app/
│   ├── backend/                         API FastAPI et calculs de planification
│   ├── frontend/                        Interface React et tests de navigation
│   ├── assets/                          Démonstration et diagrammes
│   ├── reference/                       Données altimétriques historiques
│   ├── screenshots/                     Captures de référence
│   ├── archive/                         Études et captures antérieures
│   └── tests/                           Tests des services et du conteneur
├── docs/                                Préparation, guides d’entraînement, schémas et audit
├── tests/                               Tests scientifiques
└── .github/workflows/                    Intégration continue
```

| Étape | Code à examiner | Document ou résultat |
|---|---|---|
| 1. Contrôler le corpus | [Audit](scripts/audit_dataset.py) et [préparation](scripts/prepare_data.py) | [Provenance](docs/dataset_source.md) et [règles de préparation](docs/data_preparation.md) |
| 2. Construire le modèle initial | [Réseau](segmentation/model.py), [entraînement](scripts/train.py) et [notebook V1](notebooks/train_colab.ipynb) | [Architecture et apprentissage](docs/training/model_training.md) |
| 3. Ajuster le réseau | [Premier essai](scripts/finetune.py), [version optimisée](scripts/optimized_finetune.py) et [notebook V2.1](notebooks/train_optimized_colab.ipynb) | [Paramètres V2.1](configs/finetune_v21.json) et [historique disponible](experiments/v2.1/) |
| 4. Évaluer | [Calcul des métriques](segmentation/evaluation.py), [évaluation finale](scripts/evaluate_test.py) et [notebook exécuté](notebooks/5g-segmentation-v21-test-evaluation.ipynb) | [Audit de la publication](docs/release_audit.md) et [comparaison par scène](experiments/comparison/scenes.svg) |
| 5. Exploiter le masque | [Service d’inférence](app/backend/inference.py) et [interface](app/frontend/src/pages/) | [Guide technique de Studio](app/README.md) |

## Données et préparation

Le [corpus Potsdam utilisé](docs/dataset_source.md) contient **5 472 couples image RVB–masque**, de 512 × 512 pixels, issus de 38 scènes. Les répertoires d’origine `train` et `val` indiquent le rangement du miroir. Le [manifeste de partitionnement](configs/data/splits.json) définit les ensembles de l’expérience.

| Ensemble | Scènes | Couples | Rôle |
|---|---:|---:|---|
| Entraînement | 22 | 3 168 | Apprentissage sur des fenêtres aléatoires |
| Validation | 4 | 576 | Choix de l’époque à conserver |
| Test | 4 | 576 | Évaluation après sélection |
| Zone tampon | 8 | 1 152 | Scènes écartées pour limiter le voisinage spatial |

Parmi les 3 168 couples d’entraînement, 3 133 contiennent au moins un pixel supervisé. Toutes les tuiles d’une scène restent dans le même groupe. En validation et en test, les fenêtres sont fixes. En cas de chevauchement, un même pixel source ne contribue qu’une fois aux métriques. La zone tampon limite la proximité entre groupes sans établir une distance minimale vérifiée en mètres.

Le [contrat des classes](configs/data/label_contract.json) regroupe les six catégories annotées. Les identifiants prédits sont **0 pour les bâtiments** (bleu), **1 pour les arbres et la végétation basse** (vert) et **2 pour les surfaces imperméables** (gris), qui comprennent notamment les routes et les cours revêtues. Les voitures et objets divers portent la valeur d’exclusion 255 dans les cibles. Le réseau ne prédit pas de quatrième classe.

Chaque entrée comporte **128 × 128 pixels RVB**. Les valeurs sont ramenées dans [0, 1] puis normalisées par canal selon les statistiques d’ImageNet. Les transformations géométriques d’entraînement s’appliquent simultanément à l’image et au masque. Les variations de couleur, de bruit et de flou de V2.1 concernent uniquement l’image.

## Architecture et apprentissage

L’encodeur **VGG16-BN** préentraîné sur ImageNet extrait des caractéristiques à cinq échelles. Le décodeur **U-Net** reconstruit la résolution initiale en quatre étapes. Les connexions entre niveaux de même résolution aident à localiser les contours. La dernière convolution produit trois scores par pixel. Le réseau compte **18 555 395 paramètres**.

[Schéma du réseau](app/assets/architecture.svg) · [Source Draw.io du réseau](docs/diagrams/VGGNET%20Architecture.xml) · [Source Draw.io du déroulement](docs/diagrams/Segmentation_Workflow.drawio.xml)

| Expérience | Stratégie | Meilleure mIoU de validation |
|---|---|---:|
| [V1](docs/training/colab_training.md) | Encodeur gelé, apprentissage du décodeur et de la tête pendant 20 époques | 78,7675 % à l’époque 15 |
| [V2](docs/training/finetuning.md) | Premier ajustement de tout le réseau à partir de V1, arrêté après 10 époques | 77,8679 % à l’époque 8, selon le suivi du projet |
| [V2.1](docs/training/optimized_finetuning.md) | Nouvel ajustement à partir de V1 sur 40 époques, avec des taux différenciés | **79,4680 % à l’époque 23** |

V2.1 conserve les statistiques de normalisation par lots de l’encodeur tout en ajustant ses paramètres affines. L’optimiseur AdamW utilise des lots de 32 images. Les taux maximaux vont de 10⁻⁶ à 10⁻⁵ dans l’encodeur et atteignent 3 × 10⁻⁵ dans le décodeur et la tête. Après trois époques de montée progressive, ils décroissent selon une loi en cosinus. La perte combine à parts égales l’entropie croisée et la perte Dice sur les pixels valides.

Le [journal Colab](experiments/v2.1/colab-through-34/history.csv) couvre les époques 1 à 34. Le calcul a repris sur [Kaggle](notebooks/5g-segmentation-v21-resume.ipynb). La ligne numérique de l’époque 35 manque et les [valeurs conservées pour les époques 36 à 40](experiments/v2.1/kaggle-recovery/README.md) sont arrondies. Le modèle retenu reste celui de l’époque 23. Les notebooks exécutés documentent les expériences et dépendent de ressources propres aux plateformes.

## Évaluation sur Potsdam

Pour chaque classe, l’IoU est le rapport entre l’intersection et l’union des pixels prédits et annotés. Les matrices de confusion des quatre scènes sont additionnées avant le calcul. La mIoU est la moyenne des trois IoU, avec le même poids pour chaque classe. L’évaluation porte sur **8 836 fenêtres et 139 548 663 pixels valides**.

| Indicateur | [V1](experiments/v1/test/metrics.csv) | [V2.1](experiments/v2.1/test/metrics.csv) | Gain en points |
|---|---:|---:|---:|
| IoU des bâtiments | 73,8044 % | 79,4250 % | +5,6206 |
| IoU de la végétation | 88,0983 % | 89,0150 % | +0,9167 |
| IoU des surfaces revêtues | 65,8814 % | 74,0596 % | +8,1782 |
| **mIoU** | **75,9281 %** | **80,8332 %** | **+4,9052** |
| Exactitude globale | 89,0284 % | 91,0985 % | +2,0701 |

Les gains sont calculés avant arrondi. Les surfaces revêtues progressent le plus et restent la classe la plus difficile. V2 n’a pas fait l’objet d’un test indépendant. Les [métriques détaillées](experiments/v2.1/test/metrics.json) et la [matrice de confusion](experiments/v2.1/test/confusion.png) permettent de vérifier les résultats.

## Studio

Depuis [l’accueil](app/screenshots/studio_home.png), choisir **Apply Segmentation** pour ouvrir une image. L’application exécute le modèle sur CPU et réutilise le même masque dans les trois outils de planification. La [scène de démonstration 6_10](app/assets/demo.json) appartient à l’ensemble d’entraînement. Elle illustre les commandes de l’interface et reste distincte des quatre scènes de test.

| Espace | Utilisation et interprétation |
|---|---|
| [Segmentation](app/screenshots/segmentation_viewer.png) | Charger une image, comparer les classes prédites à l’original et exporter le masque. Le traitement par tuiles complète les bords puis restitue les dimensions originales. Sans masque de référence, l’analyse reste qualitative. |
| [Densité d’obstacles](app/screenshots/obstacle_density.png) | Le [calcul par cellule](app/backend/density.py) divise la somme pondérée des pixels par leur effectif réel. Par défaut, un bâtiment pèse 1, la végétation 0,4 et le revêtement 0. Cet indice décrit l’occupation du sol. |
| [Visibilité directe](app/screenshots/line_of_sight.png) | Sur un sol plat, les bâtiments mesurent par hypothèse 15 m. Le montage de 10 m place l’émetteur à 10 m au sol ou 25 m sur un toit. Le récepteur est à 1,5 m. Ces trois hauteurs sont modifiables. Le [tracé géométrique](app/backend/los.py) permet de vérifier un rayon exact et sa première obstruction. |
| [Placement d’antenne](app/screenshots/antenna_placement.png) | Le [sélecteur](app/backend/placement.py) écarte les toits trop petits ou trop étroits et garde une marge aux bords. Il choisit le pixel admissible le plus proche du barycentre des surfaces revêtues. À défaut de revêtement, il utilise le centre de l’image. Sans toiture admissible, il ne propose aucun site. |
| [Analyse des résultats](app/screenshots/training_analytics.png) | Examiner les courbes, les taux d’apprentissage, les résultats par classe et les matrices de confusion. |
| [Architecture](app/screenshots/model_architecture.png) | Parcourir les schémas du réseau et du projet, puis télécharger les sources Draw.io ou les aperçus SVG. |

## Installation

### Démonstration avec Docker

Sous Windows, installer Git, Git LFS et Docker Desktop avec les conteneurs Linux x86-64 et Compose v2. Si le dépôt est déjà présent, ouvrir PowerShell à sa racine et passer directement au deuxième bloc.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/Oumnia-Isert2-DL/DL-OUMNIA-ISERT2.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location DL-OUMNIA-ISERT2
```

Récupérer uniquement les poids V2.1 et lancer le service.

```powershell
git lfs pull --include="models/releases/v2.1/best.pt" --exclude=""
docker compose up --build -d --wait --wait-timeout 150
Invoke-RestMethod http://127.0.0.1:8769/api/health
```

La réponse doit indiquer `available = True`, `model = V2.1`, `app_version = V3.0.7` et `device = cpu`. Le conteneur vérifie l’[empreinte des poids](models/releases/v2.1/release.json). Si le port 8769 est occupé, définir `$env:STUDIO_PORT` avant le démarrage et adapter les adresses.

1. Ouvrir [Studio](http://127.0.0.1:8769), puis choisir **Apply Segmentation → Use demo image → Run segmentation**.
2. Dans **Obstacle Density**, conserver les coefficients initiaux. L’indice global doit être de **46,02 %**.
3. Dans **Antenna Placement**, cliquer sur **Run placement**. Le repère bleu apparaît en **(212, 214)**, en pixels depuis le coin supérieur gauche.
4. Dans **Line of Sight**, choisir un observateur puis une cible pour examiner le trajet. Le vert indique une trajectoire libre et le rouge une obstruction selon les hauteurs saisies.

Pour arrêter le service, exécuter `docker compose down` dans le même dossier. Pour une installation native, suivre le [guide Windows pour Python 3.11 et Node.js](app/README.md#first-installation-on-windows) et utiliser [Start-Studio.ps1](Start-Studio.ps1).

### Vérifications locales

Dans un environnement Python 3.11, les commandes suivantes contrôlent le code et les tests scientifiques avec les dépendances de l’intégration continue. Les tests CUDA sont conditionnés à la présence d’un GPU. Le [guide de vérification](docs/verification.md) détaille les tests du service et du navigateur.

```powershell
python -m pip install -r requirements-ci.txt
python -m ruff check .
python -m pytest -q
```

## Limites et perspectives

La résolution au sol, les matériaux et les formes urbaines peuvent différer de ceux de Potsdam. Une confusion entre toit et chaussée peut déplacer le barycentre ou modifier une intersection. Une évaluation sur des quartiers marocains annotés et séparés spatialement permettrait de quantifier ce transfert avant un nouvel ajustement.

Les outils supposent des hauteurs uniformes, sans hauteur propre pour la végétation. Le filtrage des véhicules reste approximatif. La géométrie ne fournit ni puissance reçue, ni RSRP, ni SINR. Il faudrait intégrer le relief, les hauteurs mesurées, les paramètres radio et des observations de terrain pour évaluer un modèle de propagation. La décision d’installation demanderait aussi des données sur les usagers, le trafic, l’accès et la résistance des toitures.

## Références et traçabilité

- ISPRS, [2D Semantic Labeling Contest – Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx). Le [contrat des annotations](configs/data/label_contract.json) précise le codage du miroir utilisé.
- K. Simonyan et A. Zisserman, [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556), ICLR, 2015.
- O. Ronneberger, P. Fischer et T. Brox, [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), MICCAI, 2015.
- I. Loshchilov et F. Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), ICLR, 2019.
- UIT-R, *Affaiblissement dû à la végétation*, recommandation P.833-10, 2021. Cette référence situe une limite de l’approche géométrique.

Le [guide de lecture du dépôt](docs/README.md) distingue les éléments nécessaires à la démonstration, les preuves expérimentales et les documents historiques.
