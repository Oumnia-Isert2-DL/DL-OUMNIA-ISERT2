# Guide de lecture du dépôt

Pour lancer le démonstrateur, suivre les [instructions à la racine](../README.md#installation). Pour contrôler les résultats, commencer par les fichiers de test de [V1](../experiments/v1/test/) et de [V2.1](../experiments/v2.1/test/). Chaque dossier contient les mesures globales, les résultats par scène, la matrice de confusion et des exemples de prédictions.

## Du corpus au modèle publié

| Étape | Rôle des fichiers |
|---|---|
| Inventaire | La [source du miroir](dataset_source.md) précise la révision et les volumes. Le [premier audit](dataset_audit.md) et les [éléments de contexte](dataset_audit_context.md) expliquent pourquoi la couleur seule ne permettait pas d’interpréter les étiquettes. Le [contrat final](../configs/data/label_contract.json) fait foi. |
| Préparation | Le [protocole](data_preparation.md), le [bilan du découpage](data_preparation.json) et le [contrôle de chargement](data_smoke.json) documentent les traitements de [data_pipeline](../data_pipeline/). Les trois [illustrations](data_examples/) sont distinctes des PNG sources. |
| V1 | Le [modèle](training/model_training.md), les [mesures sur CPU](training/model_benchmark.md) et le [guide Colab](training/colab_training.md) décrivent le premier entraînement. Le [notebook](../notebooks/train_colab.ipynb) vérifie les empreintes de ses sources. Le fichier [training.json](../configs/training.json) donne les valeurs locales par défaut. |
| V2 puis V2.1 | Le [premier ajustement](training/finetuning.md) et son [notebook](../notebooks/train_finetune_colab.ipynb) précèdent le [protocole V2.1](training/optimized_finetuning.md). Les deux partent de V1. Le [notebook optimisé](../notebooks/train_optimized_colab.ipynb) et la [reprise Kaggle](../notebooks/5g-segmentation-v21-resume.ipynb) retracent les deux environnements utilisés pour V2.1. |
| Évaluation | Le [notebook de test Colab](../notebooks/test_colab.ipynb) décrit le protocole. Le [test final Kaggle](../notebooks/5g-segmentation-v21-test-evaluation.ipynb) conserve les sorties exécutées. Le [visualiseur local](../notebooks/test_visualization.ipynb) permet l’examen des images. |
| Publication | L’[audit de publication](release_audit.md) distingue le point de contrôle complet évalué et les poids d’inférence distribués. Le [descriptif de V2.1](../models/releases/v2.1/release.json) fournit les empreintes. Les poids ne suffisent pas à reprendre une session d’entraînement avec son optimiseur. |
| Application | Le [guide de Studio](../app/README.md) documente les services et les exports. Les [contrôles](verification.md) utilisent la scène de démonstration fournie avec l’application. |

## Ce qui est nécessaire selon l’usage

- **Démonstration** — Le [Dockerfile](../Dockerfile) utilise les sources de Studio, les modules Python requis, les poids V2.1 et une sélection des artefacts scientifiques. Le [contexte de construction](../.dockerignore) exclut les images privées et le corpus d’entraînement.
- **Étude des résultats** — Les [comparaisons](../experiments/comparison/) et les rapports archivés se consultent sans GPU. Les quatre exemples de meilleur recouvrement identiques entre V1 et V2.1 restent dans leurs dossiers respectifs pour conserver chaque rapport complet.
- **Reproduction** — Les données complètes, les poids V1 et les environnements distants concernent les expériences d’origine. Les chemins des notebooks, des configurations et des scripts sont conservés car ils interviennent dans les contrôles de provenance. Les essais en ligne nécessitent leurs propres ressources et autorisations.
- **Historique** — Le [plan initial](archive/initial_setup.md), les [essais géospatiaux](../app/archive/geospatial.md), les [vérifications antérieures](../app/archive/verification.md) et les [anciennes captures](../app/archive/screenshots/) décrivent des étapes passées. Les fichiers de référence altimétrique servent aux tests de compatibilité. Seule la reconstruction de cette référence avec [l’importateur historique](../app/prepare_elevation.py) nécessite en plus `laspy` et `lazrs` pour lire les fichiers LAZ. Studio V3.0.7 suppose des hauteurs uniformes.
- **Fichiers locaux** — Les résultats temporaires, caches, archives de transfert et images personnelles restent hors du suivi Git. Les tests de navigation enregistrent leurs captures dans `app/frontend/test-results/screenshots/` par défaut. Les [illustrations de référence](../app/screenshots/) restent séparées.
