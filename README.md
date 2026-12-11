# Apprentissage fédéré vertical (VFL) multimodal non-IID : pneumonie bactérienne

Mini-projet du cours d'**apprentissage fédéré**. Des radiographies thoraciques et des dossiers
patients sont répartis sur plusieurs hôpitaux ; un **serveur indépendant** entraîne un modèle commun sans jamais
recevoir les images. On étudie l'effet de l'hétérogénéité des données (non-IID), plusieurs méthodes
d'agrégation, trois attaques et plusieurs défenses.

- **Rapport** : [`rapport/rapport.pdf`](rapport/rapport.pdf) (source LaTeX : [`rapport/rapport.tex`](rapport/rapport.tex))
- **Jeu de données** : [`electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans`](https://huggingface.co/datasets/electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans) (Hugging Face)

## Architecture

- **K hôpitaux** (5 en simulation, 3 dans la démo) : chacun détient un sous-ensemble de patients
  (partition non-IID de Dirichlet) et deux parties : un encodeur **image** (CNN) et un encodeur **métadonnées** (MLP).
- **Serveur indépendant** : reçoit les embeddings (jamais les images), les concatène, entraîne le modèle global,
  renvoie à chaque hôpital le gradient de ses embeddings, puis agrège les encodeurs de même type
  (FedAvg, FedProx, FedNova, Krum, Multi-Krum, médiane, écrêtage de norme).
- Dans ce design, chaque hôpital fournit les labels de ses patients (nécessaire pour étudier l'empoisonnement des labels).

## Structure du dépôt

```
lib/                     code partagé : common.py (données, modèles, métriques, Dirichlet), net.py (sockets),
                         vfl.py (moteur VFL + agrégations), vfl_attack.py (attaques + défenses)
1_preparation/           download_data.py, explore.py (audit des données, test de fuite), preprocess.py, partition.py
2_baselines/             baselines.py (image seule, métadonnées seules, multimodal centralisé)
3_vfl_non_iid/           experiments.py, summarize.py, paired.py (comparaison des agrégations)
4_attaques_defenses/     attack_experiments.py, summarize_attack.py, make_figures.py
5_demo_sockets/          serveur.py, client.py, run_demo.py (démo serveur + hôpitaux)
rapport/                 rapport.tex (+ rapport.pdf)
data/                    données (non versionnées : à télécharger, voir ci-dessous)
results/                 tableaux, figures, résultats bruts (JSON) ; demo/ = logs de démo ;
                         archive/ = protocole séquentiel abandonné (conservé pour mémoire, non exécutable tel quel)
```

## Installation

Python 3.10 ou plus récent.

```bash
python -m venv venv
# Windows :
venv\Scripts\activate
# Linux / macOS :
source venv/bin/activate

pip install -r requirements.txt
# PyTorch (version GPU CUDA 12.1 ; pour CPU : pip install torch)
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Données

Les données (environ 1 Go) ne sont pas dans le dépôt. Téléchargement dans `data/` :

```bash
python 1_preparation/download_data.py
```

Ou à la main depuis la page Hugging Face ci-dessus : `data/Xray-images/` (dossiers `TRAIN` et `TEST`) et `data/Comprehensive_Metadata.csv`.
**Vérifie la licence du jeu de données sur sa page avant toute redistribution.**

## Exécution (dans l'ordre)

Chaque script se lance depuis n'importe quel dossier. Les longues expériences sont reprenables : les runs déjà terminés sont ignorés.

```bash
# 1. Préparation
python 1_preparation/explore.py                          # audit des données + test de fuite des métadonnées
python 1_preparation/preprocess.py --calibrate           # (optionnel) calibration du bruit sur les métadonnées
python 1_preparation/preprocess.py --sym_q 0.7 --wbc_noise 6
python 1_preparation/partition.py                        # Dirichlet 0.1 / 0.5 / 1.0, graines 0 à 4

# 2. Références centralisées
python 2_baselines/baselines.py

# 3. VFL non-IID : comparaison des agrégations
python 3_vfl_non_iid/experiments.py mu_sweep             # (optionnel) choix de mu pour FedProx
python 3_vfl_non_iid/experiments.py grid --mu 0.1        # 60 runs
python 3_vfl_non_iid/summarize.py
python 3_vfl_non_iid/paired.py

# 4. Attaques et défenses
python 4_attaques_defenses/attack_experiments.py
python 4_attaques_defenses/attack_experiments.py --aggs clip clipnoise
python 4_attaques_defenses/summarize_attack.py
python 4_attaques_defenses/make_figures.py
```

### Démo (serveur et hôpitaux par sockets)

```bash
python 5_demo_sockets/run_demo.py --rounds 20 --alpha 1.0
python 5_demo_sockets/run_demo.py --rounds 20 --malicious 1      # l'hôpital 1 inverse ses labels
```

À la main, dans 4 terminaux : `serveur.py`, puis `client.py --id 0`, `--id 1`, `--id 2`.

## Résultats principaux

L'**AUC de test** est la métrique de référence (le seuil de décision à 0,5 n'est pas recalibré). Les valeurs sont
des moyennes sur 5 graines des 5 derniers rounds.

Références centralisées (3 graines) : image 0,941 ; métadonnées 0,768 ; multimodal 0,957.

| α (Dirichlet) | FedAvg | FedProx | FedNova | FedProx+FedNova |
|---|---|---|---|---|
| 1,0 | 0,927 | 0,935 | 0,926 | 0,925 |
| 0,5 | 0,877 | 0,893 | 0,866 | 0,885 |
| 0,1 | 0,821 | 0,804 | 0,805 | 0,798 |

Les écarts entre méthodes (écarts-types de 0,01 à 0,07 selon la graine) sont plus petits que les écarts entre graines :
aucune méthode ne bat FedAvg de façon fiable.

Attaque d'un hôpital (α = 0,5) :

| | Sans attaque | Label flipping | Backdoor (AUC / gain du trigger) | Model poisoning |
|---|---|---|---|---|
| FedAvg | 0,885 | 0,619 | 0,917 / 0,91 | 0,495 |
| Krum | 0,854 | 0,708 | 0,823 / 0,23 | 0,800 |
| Médiane | 0,867 | 0,680 | 0,875 / 0,60 | 0,815 |
| Écrêtage | 0,895 | 0,806 | 0,914 / 0,85 | 0,727 |

Gain du trigger = part des pneumonies classées « Normal » avec le trigger moins la même part sans trigger.

![AUC par attaque et par agrégation](results/fig_attacks_auc.png)
![Gain du trigger de la backdoor](results/fig_backdoor_gain.png)

## Limites

- Métadonnées synthétiques et très prédictives : la CRP a été supprimée, du bruit ajouté sur WBC et 70 % des symptômes permutés (voir `explore.py`).
- L'hôpital malveillant détient 29 % à 53 % des données : c'est un pire cas.
- Krum, la médiane et l'écrêtage ne protègent que l'agrégation des encodeurs, pas les embeddings ni les labels reçus par le serveur ;
  aucune défense testée ne bloque la backdoor de façon fiable.
- Le bruit gaussien n'est pas calibré : ce n'est pas une garantie de confidentialité différentielle.
- Écart important entre validation et test ; la démo n'utilise que 3 hôpitaux, FedAvg et aucune défense.
- Reproductibilité : les graines sont fixées, mais le non-déterminisme du GPU peut faire varier fortement un run qui s'effondre.

## Auteur

EL MAHDI MAJDI — BIAM. Encadrant : Pr. ABOUSSALEH ILYASSE.

## Licence

Code sous licence MIT (voir `LICENSE`). Le jeu de données reste soumis à sa propre licence.
