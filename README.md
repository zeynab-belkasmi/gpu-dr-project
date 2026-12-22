# GPU Acceleration of a Diabetic Retinopathy Classification Pipeline

Projet « Programmation GPU et optimisation des performances » (2026).
Classification de la rétinopathie diabétique en 5 grades (ALFEDIAM 0 à 4) sur le dataset FDR26 :
on profile un pipeline CPU de référence, on identifie ses goulots, puis on le refond et on l'accélère
sur GPU sans dégrader la qualité de classification.

**Équipe** : Zeynab Belkasmi, Ouiam Ouatat, Amina Ouaayi, Meryem Ramdi

**Rapport final** : [`report/final_report.pdf`](report/final_report.pdf) (source : [`report/final_report.md`](report/final_report.md)).
Chaque chiffre du rapport est lu dans un fichier de `results/`, nommé à côté du chiffre.

---

## Sommaire

1. [Résultats principaux](#résultats-principaux)
2. [Organisation du dépôt](#organisation-du-dépôt)
3. [Matériel et environnement](#matériel-et-environnement)
4. [Installation](#installation)
5. [Données](#données)
6. [Lancer le baseline CPU](#lancer-le-baseline-cpu)
7. [Lancer le pipeline optimisé](#lancer-le-pipeline-optimisé)
8. [Reproduire le profilage et les benchmarks](#reproduire-le-profilage-et-les-benchmarks)
9. [Reproduire l'évaluation du modèle](#reproduire-lévaluation-du-modèle)
10. [Tests](#tests)
11. [Problèmes connus et compatibilité](#problèmes-connus-et-compatibilité)
12. [Documents](#documents)

---

## Résultats principaux

Tous les chiffres viennent de [`results/tables.md`](results/tables.md) (généré par `scripts/make_figures.py`).

| | Baseline CPU | Pipeline optimisé | Gain |
|---|---|---|---|
| Époque en régime établi (Colab T4, même machine) | 285,4 ± 0,7 s | 4,36 ± 0,02 s | **×65,4** |
| Entraînement complet, 5 époques | 1 427,5 s | 23,5 s | **×60,7** |
| Macro-F1 sur le **test** (utilisé une seule fois, 3 seeds) | 0,313 ± 0,010 | 0,590 ± 0,021 | +0,28 |
| Accuracy test | 0,357 ± 0,014 | 0,598 ± 0,020 | +0,24 |
| Kappa pondéré quadratique (test) | 0,33 | 0,84 | |

- **Goulot principal du baseline** : le chargement des images (décodage JPEG + resize), **65,4 %** d'une
  époque CPU profilée (`results/profile_stages.json`). D'après la loi d'Amdahl, toute optimisation qui
  laisse ce chargement intact plafonne à ×2,89.
- **Optimisations retenues** : cache d'images décodées, prétraitement (CLAHE, crop circulaire, normalisation)
  en noyaux GPU batchés et précalculé une fois, dataset résident en mémoire GPU, précision mixte (AMP),
  `channels_last`. Puis refonte du modèle : ResNet-18 préentraîné, schedule cosinus, 320 px, batch 64.
- **Gain GPU et gain modèle séparés** (même machine, même modèle CNN de référence) : ×25,6 en passant sur
  GPU seulement, ×135 avec tout le pipeline GPU. Le passage à ResNet-18 en 320 px coûte du temps
  (×43,7 au lieu de ×135) mais fait passer le macro-F1 validation de 0,31 à 0,57.
- **Ablation** (`results/week4/ablation.csv`, 3 seeds) : l'AMP est l'optimisation la plus utile (×4,54),
  puis `channels_last` (×1,31), les données résidentes sur GPU (×1,23) et le précalcul (×1,17).
  L'autotuning cuDNN et l'AdamW fusionné n'apportent rien de mesurable.
- **Profil GPU final** : GPU inactif 0,4 % du temps. Le pipeline est maintenant limité par le calcul
  (convolutions, batch norm, pooling), plus par les entrées.

---

## Organisation du dépôt

La structure suit celle recommandée par l'énoncé (§8.A). La référence CPU et la version optimisée sont
séparées ; `src/train.py` est le moteur commun, piloté par une config YAML.

```
gpu-dr-project/
├── README.md
├── requirements.txt
├── configs/
│   ├── baseline.yaml            # référence CPU (CNN de référence, 224 px)
│   ├── optimized.yaml           # configuration finale figée (ResNet-18, 320 px, GPU)
│   ├── optimized_cnn.yaml       # pipeline GPU optimisé, modèle de référence inchangé
│   └── exp_*.yaml               # une config par expérience : un seul changement à la fois
├── src/
│   ├── paths.py                 # tous les chemins (aucun chemin en dur ailleurs)
│   ├── data_loader.py           # Module A : lecture, décodage, resize, cache décodé
│   ├── preprocess_cpu.py        # Module B (CPU) : CLAHE, crop circulaire, normalisation
│   ├── preprocess_gpu.py        # Module B (GPU) : mêmes opérations, batchées en PyTorch
│   ├── filters_cpu.py           # Module C (CPU) : gaussien, médian, canal vert, contraste
│   ├── filters_gpu.py           # Module C (GPU) : PyTorch et CuPy
│   ├── gpu_resident.py          # dataset entier en mémoire GPU, augmentation GPU (Module D)
│   ├── prefetcher.py            # recouvrement copie H2D / calcul
│   ├── model.py                 # CNN de référence, ResNet-18/50, EfficientNet-B0
│   ├── train.py                 # Module E : boucle d'entraînement commune (CPU ou GPU)
│   ├── train_cpu.py             # point d'entrée baseline   -> results/baseline/
│   ├── train_gpu.py             # point d'entrée optimisé   -> results/optimized/
│   ├── evaluate.py              # métriques, matrice de confusion
│   └── utils.py                 # seeds, timers synchronisés, warm-up GPU
├── benchmarks/                  # profilage et mesures (voir section 8)
├── scripts/                     # données, splits, ablation, évaluation test, figures
├── tests/                       # prétraitement, pipeline de données, équivalence CPU/GPU
├── splits/splits.csv            # split train/val/test figé, au niveau patient
├── notebooks/                   # exécution Colab (semaine 4) et vérifications Kaggle
├── results/                     # CSV/JSON de mesures, figures, logs (versionnés)
│   ├── tables.md                # Tables 2-3, ablation, Amdahl, portabilité
│   ├── metrics.json             # métriques de classification
│   ├── timing.csv               # temps par étape CPU vs GPU
│   └── figures/                 # Figures 1 à 6 du rapport
├── report/                      # rapports hebdomadaires et rapport final (.md + .pdf)
├── docs/                        # diagramme du pipeline, proposition de refonte, cahier de labo
└── environment/
    └── hardware_software.md     # Table 1 : matériel et logiciels
```

---

## Matériel et environnement

Deux machines ont servi. Chaque comparaison CPU/GPU est faite **sur une seule machine**.

| | Semaines 1-2 (profilage, traitement d'image) | Semaines 3-4 (bout en bout, ablation, test) |
|---|---|---|
| Machine | Portable, AMD Ryzen 7 8845HS (8 cœurs), 16 Go RAM | Google Colab |
| GPU | NVIDIA RTX 4070 Laptop, 8 Go, CC 8.9 | NVIDIA Tesla T4, 16 Go, CC 7.5 |
| OS | Windows 11 (+ WSL2 Ubuntu pour la portabilité) | Linux |
| Logiciels | Python 3.14, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 9.24 | PyTorch 2.11.0+cu130 |

Détail complet (versions, drivers, threads, disque) : [`environment/hardware_software.md`](environment/hardware_software.md),
`results/environment.json` et `results/colab_t4/environment.json`.

**Configuration requise**

- Python ≥ 3.10, environ 3 Go de disque (dataset 1,7 Go + cache décodé ≈ 0,5 Go + venv).
- **Baseline CPU** : n'importe quelle machine ; compter ≈ 5 min par époque sur 8 cœurs.
- **Pipeline optimisé** : un GPU NVIDIA avec CUDA. La config finale atteint ≈ 3,4 Go de mémoire GPU au pic
  (`results/week4/ablation.csv`), donc un GPU de 6 Go suffit. Sans GPU local, le notebook
  [`notebooks/week4_colab.ipynb`](notebooks/week4_colab.ipynb) tourne sur un T4 gratuit de Colab.

---

## Installation

```bash
git clone https://github.com/zeynab-belkasmi/gpu-dr-project.git
cd gpu-dr-project
python -m venv .venv
# Windows : .venv\Scripts\activate    |   Linux/macOS : source .venv/bin/activate

# 1. PyTorch d'abord, avec la roue CUDA qui correspond à la "CUDA Version" de nvidia-smi
#    (driver >= 580 -> cu130, sinon cu128 ou cu126). Sinon pip installe une roue CPU sous Windows.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 2. Le reste
pip install -r requirements.txt

# 3. Optionnel : CuPy, pour les variantes CuPy du filtre médian (cupy-cuda12x pour CUDA 12)
pip install cupy-cuda13x

# Vérification
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Toutes les commandes se lancent **depuis la racine du dépôt**, venv activé.

---

## Données

FDR26, Zenodo record 20605487, licence CC BY 4.0. Le dataset (1,7 Go) n'est pas dans le dépôt. Une commande
le télécharge, vérifie les MD5 et l'extrait (elle peut être relancée sans risque) :

```bash
python scripts/download_data.py
```

Par défaut, les données vont dans `./data/` (ignoré par git). Pour les mettre ailleurs, définir `FDR26_DATA`
avant toute commande :

```bash
export FDR26_DATA=/content/data            # Linux / Colab
$env:FDR26_DATA = "D:\datasets\fdr26"      # Windows PowerShell
```

Arborescence attendue :

```
data/
├── FDR26_classification.zip
├── metadata_classification_DR.xlsx      # étiquettes : grade 0-4 et identifiant patient par image
├── FDR26_classification/                # images extraites (détail : docs/dataset_structure.txt)
└── cache/                               # cache d'images décodées, reconstruit seul au premier run (~20 s)
```

**Étiquettes et splits.** Les grades viennent de `metadata_classification_DR.xlsx`. Le split est figé dans
[`splits/splits.csv`](splits/splits.csv) et identique pour tous les runs : StratifiedGroupKFold au niveau
patient, seed 42, 70/15/15, soit **2 099 / 450 / 450 images**. Aucun patient n'apparaît dans deux splits.
Il a été produit par `python scripts/make_splits.py` ; le relancer n'est pas nécessaire.
Les classes ne sont qu'à peu près équilibrées (504 / 701 / 583 / 632 / 579 images pour les grades 0 à 4).
L'image `2T2SALA702` listée dans les métadonnées manque dans l'archive Zenodo : 2 999 images sont utilisées.

---

## Lancer le baseline CPU

```bash
python src/train_cpu.py
```

Entraîne le CNN de référence (`configs/baseline.yaml`, 224 px, 5 époques) sur CPU et écrit
`results/baseline/` (`history.json`, `resources.csv`, log). Métriques sur la **validation** (le test n'est
pas touché à ce stade) :

```bash
python src/evaluate.py --config configs/baseline.yaml --run baseline --device cpu --split val
```

---

## Lancer le pipeline optimisé

```bash
python src/train_gpu.py
# équivalent à :
python src/train.py --config configs/optimized.yaml --device cuda --run optimized --monitor
# autre seed :
python src/train.py --config configs/optimized.yaml --device cuda --run optimized_s43 --seed 43 --monitor
```

Sortie : `results/optimized/`. Les checkpoints vont dans `checkpoints/` (non versionné, trop lourd).

Chaque optimisation peut être isolée avec sa config `configs/exp_*.yaml`, qui ne change qu'un paramètre
par rapport à sa référence (par exemple `exp_amp_off.yaml`, `exp_channels_last_off.yaml`,
`exp_resident_off.yaml`, `exp_clahe_off.yaml`).

> **Sous Windows**, utiliser `configs/exp_channels_last_off.yaml` ou WSL2 pour mesurer des temps : voir
> [Problèmes connus](#problèmes-connus-et-compatibilité).

---

## Reproduire le profilage et les benchmarks

Les fichiers de `results/` versionnés sont ceux cités par les rapports. Relancer une commande les réécrit ;
pour garder les originaux, passer `--out` ou `--run` avec un autre nom.

### Profilage du baseline (semaine 1)

| Ce qui est mesuré | Commande | Sorties |
|---|---|---|
| Matériel et logiciels (Table 1) | `python scripts/record_env.py` | `results/environment.json` |
| cProfile, 1 époque, temps par étape | `python benchmarks/profile_baseline.py` | `results/profile_stages.json`, `results/profile_baseline.txt` |
| Module A : lecture, décodage, resize | `python benchmarks/profile_io.py` | `results/week1/loading_breakdown.json` |
| line_profiler + PyTorch Profiler (CPU) | `python benchmarks/profile_line.py` | `results/week1/` |
| Temps par étape CPU vs GPU (64 images) | `python benchmarks/benchmark_stages.py --n 64` | `results/timing.csv` |
| Effet de la synchronisation CUDA sur les mesures | `python benchmarks/sync_demo.py` | `results/sync_demo.json` |

### Refonte et accélération du traitement d'image (semaine 2)

| Ce qui est mesuré | Commande | Sorties |
|---|---|---|
| Cache décodé et alternatives de chargement | `python benchmarks/benchmark_loading.py` | `results/week2/loading.csv`, `cache.json` |
| Prétraitement et filtres CPU vs GPU, équivalence numérique | `python benchmarks/benchmark_gpu_processing.py` | `results/week2/*.csv` |
| Nsight Systems | `nsys profile -t cuda,nvtx --stats=true -o results/week2/nsys_preprocess python benchmarks/nsys_preprocess.py` | `results/week2/nsys_stats.txt` |

### Pipeline de bout en bout, ablation, profil GPU (semaines 3-4)

Le plus simple : [`notebooks/week4_colab.ipynb`](notebooks/week4_colab.ipynb) sur Colab T4 (Partie A puis
Partie B) enchaîne les commandes ci-dessous.

| Ce qui est mesuré | Commande | Sorties |
|---|---|---|
| Expériences de la semaine 3 (un changement à la fois) | `python scripts/week3_experiments.py` | `results/exp_*/` |
| Bout en bout CPU vs GPU, même machine | `python benchmarks/benchmark_end_to_end.py --epochs 2 --repeats 3 --cpu-repeats 2` | `results/week4/end_to_end.csv`, `end_to_end_runs.csv` |
| Profil GPU de la config finale | `python benchmarks/profile_gpu.py --config configs/optimized.yaml` | `results/week4/profile_optimized/` |
| Ablation : une optimisation coupée à la fois, 3 seeds | `python scripts/week4_ablation.py` | `results/week4/ablation.csv`, `ablation_runs.csv` |
| Portabilité RTX 4070 : `channels_last` sous Windows et WSL2 | `python benchmarks/bench_channels_last.py --out results/rtx4070/channels_last_windows.json` | `results/rtx4070/` |
| Figures 1 à 6, Tables 2 et 3 | `python scripts/make_figures.py` | `results/figures/fig*.png`, `results/tables.md`, `results/metrics.json` |

**Méthode de mesure** (détail dans le rapport, §6) : warm-up du GPU avant chaque mesure (`gpu_warmup()`),
`torch.cuda.synchronize()` aux bornes de chaque chrono, première époque (« froide ») séparée des époques
en régime établi, copies hôte → GPU incluses dans les temps de bout en bout, 3 répétitions ou 3 seeds,
moyenne ± écart-type.

---

## Reproduire l'évaluation du modèle

Le jeu de **test n'a servi qu'une seule fois**, sur la config figée, après toute sélection d'hyperparamètres
(faite sur la validation). Le script refuse de le réutiliser sans le flag explicite
`--i-understand-test-reuse`.

| Ce qui est mesuré | Commande | Sorties |
|---|---|---|
| Baseline et modèle final sur le test, 3 seeds | `python scripts/week4_test_eval.py` | `results/week4/test_summary.csv`, `test_runs.csv`, `confusion_*.json` |
| Métriques ordinales (à un grade près, kappa quadratique), calculées depuis les matrices de confusion sauvegardées | `python scripts/ordinal_metrics.py` | `results/week4/ordinal_metrics.csv` |
| Un checkpoint donné, sur val ou test | `python src/evaluate.py --config configs/optimized.yaml --run optimized --split val` | `results/optimized/metrics_val.json` |
| CLAHE avec / sans, 3 seeds, validation seulement | [`notebooks/final_checks_kaggle.ipynb`](notebooks/final_checks_kaggle.ipynb) (Kaggle, GPU T4, Internet activé, Run All) | `results/week4/input_repr.csv` |

---

## Tests

```bash
python -m pytest tests -v
```

| Fichier | Vérifie |
|---|---|
| `tests/test_preprocessing.py` | CLAHE, crop circulaire, normalisation, formes et types |
| `tests/test_data_loader.py`, `tests/test_data_pipeline.py` | alignement images / étiquettes, cache, splits sans fuite patient |
| `tests/test_cpu_gpu_equivalence.py` | sorties GPU égales aux sorties CPU, à une tolérance définie |

Les tests GPU sont sautés sur une machine sans CUDA, les tests CuPy sans CuPy. Dernier log complet :
[`results/logs/pytest.log`](results/logs/pytest.log).

---

## Problèmes connus et compatibilité

- **`channels_last` ralentit sous Windows.** cuDNN y utilise des noyaux BatchNorm génériques en NHWC
  (131 ms contre 17 ms sous Linux pour la même couche). Sur la RTX 4070 sous Windows, la config figée met
  donc 13,2 s par époque contre 3,8 s sans `channels_last` (×3,5 plus lent). Sous Linux (Colab, WSL2),
  `channels_last` fait gagner ×1,3. Pour mesurer sous Windows : WSL2 ou `configs/exp_channels_last_off.yaml`.
  Détail : `results/tables.md`, section Portability.
- **GPU de portable en veille (P8, PCIe Gen1)** au démarrage : les benchmarks appellent `gpu_warmup()`
  avant de mesurer, sinon les premières copies hôte → GPU sont fausses.
- **CuPy est optionnel.** `cupy-cuda13x` pour un driver CUDA 13, `cupy-cuda12x` pour CUDA 12. S'il manque,
  les variantes CuPy du filtre médian sont sautées (tests et benchmark).
- **Workers DataLoader sous Windows** : démarrage en `spawn`, donc les transforms doivent être picklables
  (pas de lambda).
- **Résultats dépendants du matériel** : les temps absolus et certains gains (`channels_last`, nombre de
  cœurs CPU) changent d'une machine à l'autre. Les métriques de classification sont reproductibles à la
  variance entre seeds près (≈ ±0,02 de macro-F1).
- L'image `2T2SALA702` manque dans l'archive Zenodo : 2 999 images au lieu de 3 000.

---

## Documents

| Document | Contenu |
|---|---|
| [`report/final_report.pdf`](report/final_report.pdf) | Rapport technique final |
| [`report/week1_report.md`](report/week1_report.md) | Exécution du baseline, profilage, goulots |
| [`report/week2_report.md`](report/week2_report.md) | Refonte et accélération GPU du traitement d'image |
| [`report/week3_report.md`](report/week3_report.md) | Pipeline GPU de bout en bout, refonte du modèle |
| [`docs/pipeline.md`](docs/pipeline.md) | Diagramme du pipeline |
| [`docs/design_proposal.md`](docs/design_proposal.md) | Proposition de refonte liée aux goulots mesurés |
| [`docs/lab_notebook.md`](docs/lab_notebook.md) | Cahier de laboratoire, y compris les expériences sans succès |
| [`environment/hardware_software.md`](environment/hardware_software.md) | Table 1 : matériel et logiciels |
| [`results/tables.md`](results/tables.md) | Tables 2 et 3, ablation, Amdahl, portabilité |
| [`ASSIGNMENTS.md`](ASSIGNMENTS.md) | Consignes de l'enseignant, étape par étape (A1 à A8) ; avancement : `python scripts/progress.py` |

Ce projet est un exercice pédagogique de performance, pas un dispositif médical : les résultats sur FDR26
ne disent rien de la sécurité clinique ni de la généralisation à d'autres hôpitaux.
