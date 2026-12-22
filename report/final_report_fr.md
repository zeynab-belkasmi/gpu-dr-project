---
title: "Accélération sur GPU d'un pipeline de classification de la rétinopathie diabétique"
subtitle: "Rapport technique final — GPU Programming and Performance Optimization, 2026"
author: "Zeynab Belkasmi, Ouiam Ouatat, Amina Ouaayi, Meryem Ramdi"
---

**Règle suivie partout :** chaque chiffre de ce rapport est lu dans un fichier de `results/` ; le fichier est
nommé à côté du chiffre et la commande qui l'a produit figure en section 11. Les détails par semaine sont dans
`report/week1_report.md` (référence, profilage), `week2_report.md` (cache, traitement d'images sur GPU) et
`week3_report.md` (pipeline GPU, refonte du modèle). Le présent rapport ajoute le travail de la semaine 4
(profilage GPU, ablation, évaluation sur le jeu de test, mesure de bout en bout sur une même machine) et réunit
les quatre semaines.

# 1. Résumé et objectifs

Nous avons profilé, repensé et accéléré sur GPU un pipeline CPU de référence qui classe 2 999 images de fond
d'œil (FDR26) en cinq grades de rétinopathie diabétique. Le **principal goulot d'étranglement de la référence
était le chargement des images** (décodage JPEG + redimensionnement, **65,4 %** d'une époque CPU profilée,
`results/profile_stages.json`), ce qui plafonne à 2,89× (Amdahl) tout gain qui laisserait le chargement intact.
Nous l'avons supprimé avec un cache d'images décodées (CPU, 1 807× sur l'étape), déplacé le prétraitement vers
des kernels GPU par lots, gardé tout le jeu de données résident en mémoire GPU et entraîné en précision mixte
avec `channels_last`. Nous avons ensuite refondu le modèle (ResNet-18 pré-entraîné, planification cosinus,
entrée 320 px, batch 64).

Principaux résultats mesurés :

- **De bout en bout, même machine (Colab, Tesla T4 + CPU à 1 cœur) : 60,7× plus rapide** sur l'entraînement
  complet de 5 époques (1 427,5 s → 23,5 s) et **65,4× par époque stable** (285,4 s → 4,36 s),
  `results/week4/end_to_end.csv`. Le 60,7× suppose que le cache d'images décodées est déjà sur le disque ; le
  tout premier lancement, qui le construit aussi, est ≈ 10,6× plus rapide (≈ 135 s, section 7.1).
- **Jeu de test (utilisé une seule fois, 3 graines) : macro-F1 0,313 ± 0,010 → 0,590 ± 0,021**, exactitude
  0,357 → 0,598, `results/week4/test_summary.csv`. La plupart des erreurs restantes sont entre grades voisins :
  94 % des prédictions du modèle final sont à un grade près de la vérité (référence : 64 %), kappa à pondération
  quadratique 0,33 → 0,84 (`results/week4/ordinal_metrics.csv`, section 7.3).
- **Profil GPU final : le GPU est inactif 0,4 % du temps** et 0,6 % d'un pas d'entraînement est consacré à la
  manipulation des données : le pipeline est désormais limité par les kernels de convolution, de batch norm et
  de pooling du T4, et non plus par le chemin d'entrée (`results/week4/profile_optimized/summary.json`).
- **Ablation :** la précision mixte est l'optimisation isolée la plus rentable de la version finale (4,54×),
  puis `channels_last` (1,31×), les données résidentes sur GPU (1,23×) et le précalcul (1,17×) ; l'autoréglage
  de cuDNN et l'optimiseur fusionné n'apportent rien de mesurable (1,00×, 1,01×) — `results/week4/ablation.csv`.

La conclusion la plus importante : **chaque optimisation n'a payé que lorsqu'elle visait le goulot du moment**.
Le goulot est passé du décodage JPEG (CPU) au CNN sur CPU, puis au prétraitement CPU dans le chargeur à un seul
cœur, puis au prétraitement sur GPU, et enfin au calcul des convolutions sur GPU, où il se trouve aujourd'hui.

# 2. Description du problème et du pipeline

**Tâche.** Classification de la rétinopathie diabétique en 5 classes (grades ALFEDIAM 0 à 4). FDR26
(Zenodo 20605487, CC BY 4.0) : 3 000 images listées, 2 999 présentes (`2T2SALA702` manque dans l'archive),
JPEG d'une résolution source de 4,9 à 10,5 Mpx.
**Découpage** (`splits/splits.csv`, versionné, identique pour tous les runs) : StratifiedGroupKFold par patient,
graine 42, 70/15/15 → **2 099 / 450 / 450** images ; aucun patient n'apparaît dans deux ensembles (vérifié en
semaine 1). Les classes ne sont qu'approximativement équilibrées : 504 / 701 / 583 / 632 / 579 images pour les
grades 0 à 4 (DR1 en compte 1,39× plus que DR0) ; la stratification conserve les mêmes proportions dans chaque
ensemble (`report/week1_report.md`).

**Pipeline CPU de référence** (modules A à E du sujet, schéma dans `docs/pipeline.md`) :

| Module | Fonction | Travail par image |
|---|---|---|
| A Chargement | `DRDataset.load` | décodage PIL d'un JPEG d'environ 2 576×1 958, redimensionnement bilinéaire en 224×224 |
| B Prétraitement | `preprocess_image` | CLAHE sur le canal L de LAB (clip 2, tuiles 8×8), recadrage circulaire, normalisation ImageNet |
| C Filtres | `filters_cpu.py` | gaussien, médian, canal vert, étirement de contraste (mesurés à part ; hors du chemin d'entraînement) |
| D Augmentation | `augment_image` | retournement + rotation ≤ 10° (désactivée dans la référence) |
| E Entraînement | `ReferenceCNN`, `run_epoch` | 3 blocs convolutifs + MLP, 0,62 M de paramètres, 1,01 GFLOPs/image, AdamW 1e-3, 5 époques, batch 32 |

La sélection du modèle utilise toujours l'exactitude de **validation** (checkpoint de la meilleure époque) ; le
jeu de test n'est utilisé que par `scripts/week4_test_eval.py` (section 7.3).

# 3. Environnement expérimental (tableau 1)

Deux machines ont servi à toutes les mesures. **Chaque accélération de ce rapport compare deux runs sur la même
machine** ; lorsqu'un tableau mélange les machines, la machine est indiquée à côté du chiffre. La section 7.6
relance la configuration finale figée sur la machine L, sous Windows et sous WSL2 (Linux), pour tester la
portabilité. Une troisième machine, K (Kaggle), n'a servi qu'à la suite de tests finale et à la comparaison avec
et sans CLAHE de la section 7.7 : les deux comparent la qualité au sein d'une même session, et aucune
affirmation de vitesse n'en est tirée.

| Élément | Machine L (semaines 1–2) | Machine C (semaines 3–4) | Machine K (vérifications finales) |
|---|---|---|---|
| CPU | AMD Ryzen 7 8845HS, 8 cœurs / 16 threads | VM Colab, **1 cœur physique / 2 threads** | VM Kaggle, 2 cœurs physiques / 4 threads |
| RAM | 16 Go | 14 Go | 34 Go |
| GPU | RTX 4070 Laptop, 8 Go, CC 8.9, 36 SM | **Tesla T4, 15,6 Go, CC 7.5, 40 SM**, pilote 580.82 | Tesla T4 (2 présents, 1 utilisé), CC 7.5, pilote 580.178 |
| Système | Windows 11 Famille | Linux 6.6 (Colab) | Linux 6.18 (Kaggle) |
| Python / PyTorch / CUDA / cuDNN | 3.14.6 / 2.14.1+cu130 / 13.0 / 9.24 | 3.13.16 / 2.11.0+cu130 / 13.0 / 9.27 | 3.13.16 / 2.11.0+cu130 / 13.0 / 9.27 |
| OpenCV / NumPy / scikit-learn | 5.0.0 / 2.5.2 / 1.9.1 | 5.0.0 / 2.1.3 / 1.6.1 | 4.14.0 / 2.1.3 / 1.6.1 |
| Source | `environment/hardware_software.md` | `results/week4/environment.json` | `results/week4/final_checks_environment.json` |

| Configuration | Référence (`configs/baseline.yaml`) | Finale (`configs/optimized.yaml`) |
|---|---|---|
| Modèle | CNN de référence (0,62 M de paramètres) | ResNet-18, poids ImageNet (11,2 M de paramètres) |
| Entrée | 224×224, CLAHE/recadrage/normalisation sur CPU | 320×320, même prétraitement sur GPU, calculé une seule fois |
| Batch / époques / optimiseur | 32 / 5 / AdamW 1e-3, sans planification | 64 / 5 / AdamW fusionné 1e-3, planification cosinus |
| Précision / disposition mémoire | fp32 / NCHW | AMP (fp16 + GradScaler) / `channels_last` |
| Chemin des données | DataLoader, 2 workers, décodage à chaque époque | ensemble entier résident en mémoire GPU |
| Découpage | 2 099 / 450 / 450, par patient, identique | identique |

# 4. Profilage de la référence

**Méthode.** `cProfile` sur une époque CPU avec `num_workers=0` pour que le décodage soit visible dans le
processus principal (`benchmarks/profile_baseline.py`), chronomètres manuels par étape sur 64 images
(`benchmarks/benchmark_stages.py`), `line_profiler` et le PyTorch Profiler sur le pas d'entraînement CPU, et un
échantillonnage CPU/RAM toutes les secondes du run réel à 2 workers (`benchmarks/resource_monitor.py`).
Machine L.

![Figure 1 — Répartition du temps de la référence (une époque CPU profilée, 149,6 s).](../results/figures/fig1_baseline_breakdown.png)

| Rang | Étape | Temps (s) | Part | Borne d'Amdahl 1/(1−p) | Preuve |
|---|---|---|---|---|---|
| 1 | Chargement (décodage + redimensionnement) | 97,9 | **65,4 %** | 2,89× | `results/profile_stages.json` |
| 2 | Backward | 19,8 | 13,2 % | — | idem |
| 3 | Forward | 17,8 | 11,9 % | (fwd+bwd+opt) 1,34× | idem |
| 4 | Autre (Python, collate, conversions) | 7,9 | 5,3 % | — | idem |
| 5 | Prétraitement (CLAHE 3,4 s, recadrage 1,0 s, normalisation 1,5 s) | 6,0 | 4,0 % | 1,04× | idem |
| 6 | Pas de l'optimiseur | 0,2 | 0,2 % | — | idem |

Constats qui ont décidé du plan (détails dans `report/week1_report.md`) : le décodage JPEG (39,4 s) et le
redimensionnement (42,0 s) d'une image de 5 Mpx vers 0,05 Mpx dominent ; le disque n'est *pas* le problème (la
lecture du fichier représente 1,1 % du chargement avec un cache de pages chaud) ; la référence réelle à
2 workers est limitée par le chargeur (le chargement seul prend 56,4 s par époque d'entraînement contre 28,7 s
de calcul). Mesure de référence (machine L) : **85,3 s par époque, 428,3 s pour 5 époques, exactitude de
validation 0,391, macro-F1 0,350** (`results/baseline/history.json`, `metrics_val.json`).

# 5. Décisions de refonte et d'optimisation

Chaque changement est relié à la mesure qui l'a motivé, d'abord appliqué seul (`configs/exp_*.yaml`), validé,
puis re-profilé.

| # | Changement | Motivation (mesurée) | Attendu | Mesuré | Compromis |
|---|---|---|---|---|---|
| 1 | **Cache d'images décodées** (décodage + redimensionnement une seule fois dans un `.npy` uint8 mappé en mémoire) | chargement = 65,4 % (sec. 4) | ≤ 2,89× de bout en bout | chargement 1 807× (64 img, `timing.csv`) ; run CPU de 5 époques 428 → 281 s (1,53×) | +0,45 Go de disque à 224 px ; construction unique 21 s ; cache indexé par (liste d'images, taille) |
| 2 | **Prétraitement GPU par lots** (CLAHE LAB identique à OpenCV, un seul `scatter_add_` pour toutes les tuiles) | une fois l'entraînement sur GPU (4), le CLAHE CPU dans le chargeur devient l'étape suivante | 10–20× sur l'étape | 17,3× (64 img), 15,4× (128 img) ; **identique au bit près** | code spécifique, nécessite CUDA |
| 3 | **Copies hôte→GPU en uint8** au lieu de float32 | 4× moins d'octets par batch | ≤ 4× sur la copie | 3,9× (`results/week2/h2d.csv`) | — |
| 4 | **Entraînement sur GPU** | CNN sur CPU = 46 img/s après (1) | > 10× | effet du matériel seul : 25,6× par époque (machine C) | — |
| 5 | **Données résidentes sur GPU + précalcul** | après (4), le chargeur (1 cœur CPU sur Colab) alimente le GPU | supprimer tout le trafic PCIe à chaque époque | ablation : 1,23× et 1,17× (sec. 7.4) | +1,5 Go de mémoire GPU (tenseurs fp16 des ensembles d'entraînement et de validation) |
| 6 | **AMP + `channels_last` + benchmark cuDNN + AdamW fusionné** | une fois limité par le calcul, utiliser les Tensor Cores | 2× | 2,3× sur le CNN de référence (semaine 3) ; AMP seule 4,54× sur ResNet-18 à 320 px | numérique : activations en fp16 |
| 7 | **Refonte du modèle** : ResNet-18 pré-entraîné, taux d'apprentissage cosinus, 320 px, batch 64 | le CNN de référence plafonne à un F1 de validation ≈ 0,33 | + de qualité | F1 de validation 0,33 → 0,58 ; test 0,31 → 0,59 | 3,6× plus de FLOPs/image à 224 px, 2× plus de pixels à 320 px |
| 8 | Prefetcher (copies sur un flux parallèle) | recouvrir les copies | faible | aucun gain (3,92 → 3,97 s) | écarté de la version finale |
| 9 | `torch.compile` / graphes CUDA | surcoût de lancement | gain sur les petits modèles | 1,64× sur le CNN de référence mais +21 s sur l'époque froide ; rien sur ResNet-18 | laissé désactivé |

Défi de refonte (sujet, section 6), étudié un changement à la fois avec 3 graines (`report/week3_report.md`,
`results/week3_table.csv`) : **architecture** — EfficientNet-B0, ResNet-18 et ResNet-50 (4 à 24 M de
paramètres) atteignent tous un F1 de validation ≈ 0,565 à 224 px, le modèle n'est donc pas la limite ;
**représentation d'entrée** — 320 px améliore le F1 de +0,018 (12 runs), 384 px n'apporte rien de plus pour
1,5× le temps, et désactiver le CLAHE change le F1 de validation de −0,009 ± 0,021 (3 graines appariées,
section 7.7), soit rien de mesurable ; **stratégie d'entraînement** — la planification cosinus est le seul
changement qui aide, l'augmentation et la régularisation nuisent avec un budget de 5 époques, 10 à 15 époques
sur-apprennent ; **coût** — sections 7.1 à 7.4 ; **comparaison contrôlée** — même découpage, même budget,
graines 42 à 44.

# 6. Méthodologie de mesure

- **Synchronisation.** `GpuTimer` appelle `torch.cuda.synchronize()` avant et après chaque région chronométrée.
  Sans cela, un produit matriciel 8192² « prend » 0,21 ms au lieu de 90,1 ms (`results/sync_demo.json`).
- **Mise en chauffe.** `gpu_warmup()` maintient des copies et des produits matriciels en cours pendant 3 s avant
  les mesures GPU (un GPU portable au repos reste en PCIe Gen1) ; chaque configuration de bout en bout a un run
  de chauffe écarté (cache de pages, autoréglage de cuDNN, téléchargement des poids pré-entraînés, construction
  du cache). C'est pourquoi l'époque froide des runs GPU chronométrés (4,36 s) est égale à l'époque stable ; les
  entraînements sans cette chauffe ont une époque froide plus longue (5,1 s sur le T4, section 7.6).
- **Frontières de mesure.** *Préparation* (configuration, chargeurs, construction du cache ou transfert vers le
  GPU, précalcul, modèle) ; *époque froide* (époque 0) ; *époque stable* = moyenne des époques 1 à 4,
  **entraînement + validation**, transferts inclus ; *total 5 époques* = préparation + froide + 4 × stable. Les
  coûts uniques sont toujours indiqués à part.
- **Répétitions.** De bout en bout : 3 répétitions chronométrées du run GPU, 2 de la référence CPU
  (285 s/époque sur un cœur Colab) ; ablation et test : 3 graines chacun. Nous donnons moyenne ± écart-type.
- **Profilage.** `benchmarks/profile_gpu.py` donne trois vues : (1) PyTorch Profiler (CPU + CUDA), 5 pas de
  chauffe et 15 pas profilés, temps d'occupation du GPU = **union** des intervalles de kernels et de copies (et
  non la somme, qui compte en double les flux qui se recouvrent), inactivité = 1 − occupation / temps réel ;
  (2) les mêmes pas avec une synchronisation entre données, forward, backward et optimiseur, pour
  l'attribution ; (3) une époque complète d'entraînement et une de validation. Le profiler lui-même coûte
  environ 18 % (137,6 ms profilé contre 116,3 ms non profilé par pas) : les temps absolus viennent donc des
  vues (2)/(3) ou de runs non profilés, et le profiler sert aux proportions.
- **Qualité.** Macro-F1 de validation à l'époque du checkpoint pour chaque décision ; métriques de test une
  seule fois (7.3).

# 7. Résultats

## 7.1 Performances par étape et de bout en bout (tableau 2)

Lignes par étape : 64 images, machine L, CPU contre GPU sur la même machine (`results/timing.csv`). Lignes par
époque et totaux : machine C, les deux configurations sur la même machine (`results/week4/end_to_end.csv`).

| Étape du pipeline | Référence CPU (s) | Optimisé (s) | Accélération | Optimisé = |
|---|---|---|---|---|
| Chargement des images (64 img) | 2,8078 | 0,0016 | 1 806,8× | cache uint8 décodé (CPU) |
| Prétraitement (64 img) | 0,1582 | 0,0091 | 17,3× | kernels GPU par lots |
| Filtrage, 4 filtres (64 img) | 0,1944 | 0,0283 | 6,9× | GPU (torch) ; médian 22,4× avec le kernel CuPy à B = 128 |
| Augmentation (64 img) | 0,0306 | 0,0051 | 5,9× | retournement + rotation sur GPU |
| Pas d'entraînement (64 img, CNN de référence) | 0,8837 | 0,0320 | 27,6× | GPU + AMP |
| Évaluation / inférence (64 img) | 0,2995 | 0,0132 | 22,8× | GPU + AMP |
| **Entraînement par époque** (stable, train + val) | 285,41 ± 0,74 | 4,36 ± 0,02 | **65,4×** | configuration finale |
| Préparation unique | 0,3 | 1,7 | 0,2× | transfert GPU + précalcul (cache déjà construit) |
| **Pipeline total, entraînement de 5 époques** | 1 427,5 | 23,5 | **60,7×** | configuration finale, cache déjà construit |
| Pipeline total, premier run (cache construit pendant le run) | 1 427,5 | ≈ 134,9 | **≈ 10,6×** | déduit : 113,1 s de préparation du run qui a construit le cache 320 px à la place des 1,7 s ci-dessus |
| Inférence sur le test (450 img, img/s) | 19 (modèle de référence, GPU, prétraitement CPU) | 686 (modèle final, GPU) | — | `results/week4/test_runs.csv` |

**Démarrage à froid et runs répétés.** La ligne à 60,7× correspond à la situation courante : le cache d'images
décodées est construit une fois par taille d'image et réutilisé par tous les runs suivants (répétitions
chronométrées, ablation, runs de test). Le tout premier run de la configuration finale décode et redimensionne
en plus les 2 549 images d'entraînement et de validation dans ce cache : 113,1 s de préparation sur le cœur
unique de la machine C, mesurées dans le run qui a construit le cache 320 px (`exp_r18_res320_gpu`, graine 42,
`results/exp_r18_res320_gpu/history.json` ; le run suivant avec la même taille, `exp_r18_res320_bs64_gpu`, a eu
4,2 s de préparation). Remplacer les 1,7 s de préparation avec cache chaud par ces 113,1 s donne
23,5 − 1,7 + 113,1 ≈ 134,9 s, soit **≈ 10,6×** plus rapide que la référence. Cette ligne combine deux runs de
sessions Colab différentes, c'est donc une estimation ; la référence n'a pas de coût unique de ce type, car elle
décode à nouveau chaque image à chaque époque.

Les lignes de bout en bout comparent des *modèles différents* (CNN de référence à 224 px contre ResNet-18 à
320 px). Pour séparer l'effet du GPU et du pipeline de l'effet du modèle, la même machine C donne
(`results/week3_table.csv`, époque stable) :

| Étape | Run | Époque (s) | contre CPU | Macro-F1 val. |
|---|---|---|---|---|
| Référence CPU (avec cache) | `exp_cache_cpu` | 200,28 | 1,0× | — (run de chronométrage de 2 époques) |
| + GPU, même modèle et même chemin de données (**effet du matériel**) | `exp_cache_gpu` | 7,83 | 25,6× | 0,325 |
| + pipeline GPU, AMP, channels_last… (**effet du pipeline**) | `optimized_cnn` | 1,48 | 135,3× | 0,305 |
| + ResNet-18, cosinus, 320 px, batch 64 (**effet du modèle**, version finale) | `optimized` | 4,58 | 43,7× | 0,572 ± 0,022 |

Le travail sur le GPU et le pipeline rend donc le *même* modèle 135× plus rapide ; la refonte du modèle dépense
ensuite un facteur 3,1 de cette vitesse pour faire passer la qualité d'un F1 de 0,31 à 0,57–0,59. La version
finale reste **65× plus rapide par époque que la référence** sur la même machine, et elle est meilleure.

![Figure 2 — Accélérations par étape (machine L) à côté des accélérations de bout en bout (machine C).](../results/figures/fig2_speedup.png)

**Amdahl.** Le cache seul : p = 0,654, s = 1 807 → S = 1/((1 − p) + p/s) = **2,89×**, la borne elle-même ;
mesuré sur la machine L à 1,53× pour 5 époques (les 21 s de construction et le surcoût restant du chargeur sont
inclus). Toutes les accélérations d'étapes mesurées réunies (chargement 1 807×, prétraitement 17,3×, pas
d'entraînement 27,6×, « autre » 5,3 % inchangé) prédisent **15,5×** ; les 5,3 % d'« autre » plafonnent à eux
seuls à 19,0×. Les 135× mesurés pour le même modèle sont plus élevés parce que (a) ils ont été mesurés sur la
machine C, dont le cœur CPU unique rend chaque étape CPU environ 2,3× plus lente que sur la machine L (200 s
contre 86 s par époque CPU), et (b) le surcoût « autre » de Python et du collate disparaît lui aussi quand il
n'y a plus de DataLoader. C'est le propos du sujet : une accélération d'étape dit peu de chose sur
l'application tant que les fractions restantes ne sont pas connues.

## 7.2 Où passe le temps désormais : profil GPU de la configuration finale (A7.2–A7.4, A7.7)

`python benchmarks/profile_gpu.py --config configs/optimized.yaml` (machine C,
`results/week4/profile_optimized/`) :

| Grandeur | Valeur |
|---|---|
| Pas d'entraînement (batch 64, 320 px, non profilé) | **116,3 ms**, 550 img/s |
| GPU occupé (union des kernels et des copies) / inactif | 137,0 ms / pas, **inactif 0,4 %** (un trou > 50 µs tous les 15 pas) |
| Copies hôte→GPU par pas | **aucune** (seulement 0,08 Mio de GPU à GPU) |
| Kernels par pas / durée moyenne | 351 / 388 µs → pas limité par le lancement |
| Phases synchronisées | données 0,8 ms (0,6 %), forward 42,9 ms (35,6 %), backward 74,1 ms (61,6 %), optimiseur 2,6 ms (2,1 %) |
| Époque | entraînement 3,76 s (32 pas) + validation 0,31 s (8 %) = 4,07 s |

| Catégorie de kernels GPU | ms / pas | Part |
|---|---|---|
| Convolutions (cuDNN implicit-GEMM, Tensor Cores fp16, NHWC) | 67,8 | 49,9 % |
| Batch norm (cuDNN NHWC, fwd/bwd) | 25,3 | 18,6 % |
| Élément par élément (backward du ReLU, addition résiduelle, clamp) | 23,1 | 17,0 % |
| Max-pool (une seule couche : backward 10,2 ms, forward 6,7 ms) | 17,0 | 12,5 % |
| AdamW fusionné + GradScaler de l'AMP | 2,4 | 1,7 % |
| Données (randperm, lecture `index_select` du batch résident) | 0,4 | 0,3 % |

**Lecture de la trace (A7.4).** Entre deux pas d'entraînement, le GPU n'attend pas : le CPU émet les kernels
plus vite que le GPU ne les exécute (21,7 ms de temps CPU dans `forward` pour 42,9 ms de travail forward sur
GPU), la file ne se vide donc jamais, et le seul travail sur les données est une lecture de 0,4 ms en mémoire
GPU. Le goulot s'est **déplacé** du chemin d'entrée vers les kernels du modèle lui-même. La moitié du temps GPU
est de la convolution, déjà sur les Tensor Cores en fp16 et NHWC ; l'autre moitié correspond à des couches
limitées par la mémoire (batch norm, opérations élément par élément, pooling) dont le coût croît avec la taille
des activations (entrées 320²). L'unique couche de max-pool, qui coûte 12,5 %, est une piste concrète : son
kernel backward en NHWC est lent sur le T4 (section 10).

**Comparaison avec le chemin DataLoader** (`--config configs/exp_resident_off.yaml`,
`results/week4/profile_exp_resident_off/`) : pas de 140,7 ms (+21 %) ; chaque pas copie 21,3 Mio en uint8
depuis la mémoire épinglée (1,85 ms) et passe **23,7 ms** en prétraitement GPU (CLAHE à 320 px) ; le GPU n'est
toujours inactif que 0,4 % du temps, le chargeur à un cœur suit donc — ce que la conception résidente avec
précalcul supprime est du *travail* GPU (le prétraitement à chaque époque), pas de l'*attente* GPU. L'ablation
le confirme (section suivante).

## 7.3 Qualité de classification sur le jeu de test (tableau 3)

La configuration a été figée après le profil (GPU inactif < 10 %, plus de goulot sur le chemin d'entrée) et
l'ablation. `scripts/week4_test_eval.py` a ensuite entraîné chaque modèle avec les graines 42, 43 et 44, vérifié
sur la **validation** que l'évaluation reproduit l'exactitude du checkpoint (écart 0,0000 pour les six) et évalué
chaque checkpoint **une seule fois** sur les 450 images de test. Un fichier de verrou enregistre cet usage unique
(`results/week4/TEST_SET_USED.json`, 2026-10-29 02:47, MD5 des configurations). Toutes les graines sont
rapportées, aucune n'est choisie.

| Métrique (test, moyenne ± écart-type sur 3 graines) | Modèle de référence | Modèle final |
|---|---|---|
| Exactitude (accuracy) | 0,357 ± 0,014 | **0,598 ± 0,020** |
| Macro-précision | 0,358 ± 0,123 | **0,604 ± 0,014** |
| Macro-rappel | 0,363 ± 0,014 | **0,591 ± 0,023** |
| **Macro-F1** | 0,313 ± 0,010 | **0,590 ± 0,021** |
| Rappel grade 0 / 1 / 2 / 3 / 4 | 0,60 / 0,43 / **0,01** / 0,30 / 0,47 | 0,46 / 0,69 / **0,42** / 0,55 / 0,84 |
| Macro-F1 de validation des mêmes checkpoints | 0,327 | 0,562 |
| À un grade près (ordinal, voir plus bas) | 0,636 ± 0,027 | **0,943 ± 0,010** |
| Kappa à pondération quadratique (ordinal, voir plus bas) | 0,335 ± 0,026 | **0,835 ± 0,007** |
| Matrice de confusion | Fig. 3 (`results/week4/confusion_baseline.json`) | Fig. 3 (`confusion_final.json`) |

La macro-précision, le macro-rappel et le macro-F1 sont les moyennes non pondérées, sur les cinq grades, de la
précision, du rappel et du F1 « un contre tous » (scikit-learn, `average="macro"`) ; avec des classes presque
équilibrées l'exactitude reste informative, mais le macro-F1 révèle la classe que la référence ignore :
**le grade 2 n'est presque jamais prédit par la référence (rappel 0,01)**, comme déjà observé en validation en
semaine 1. Le modèle final prédit tous les grades.

![Figure 3 — Matrices de confusion sur le test, 3 graines additionnées, en % de chaque grade réel.](../results/figures/fig6_confusion.png)

Les erreurs du modèle final sont presque toutes **entre grades voisins** (0↔1, 1↔2, 2↔3, 3↔4) : aucune image de
grade 4 n'est prédite 0 ou 1 et une seule est prédite 2 (sur 261, 3 graines additionnées), alors que la
référence envoie 16 % des images de grade 4 vers le grade 0. Le point le plus faible est le grade 0 (42 %
prédits en grade 1). Le F1 de test (0,590) est légèrement *supérieur* au F1 de validation des mêmes checkpoints
(0,562) et reste dans la dispersion entre graines : rien n'indique que la vingtaine de configurations comparées
sur la validation en semaine 3 ait sur-appris cet ensemble.

**Métriques ordinales.** Les grades de rétinopathie sont ordonnés, et l'exactitude comme le macro-F1 comptent
une erreur 3 → 2 comme une erreur 3 → 0. Deux métriques ordinales classiques quantifient l'observation sur les
« grades voisins » : *à un grade près* = fraction des images de test dont le grade prédit s'écarte d'au plus un
grade du grade réel ; *kappa à pondération quadratique* = kappa de Cohen avec des poids (i − j)², soit
1 − Σ w·O / Σ w·E, où O est la matrice de confusion observée et E celle attendue par hasard d'après ses totaux
de lignes et de colonnes (0 = niveau du hasard, 1 = parfait ; identique à `cohen_kappa_score(weights="quadratic")`
de scikit-learn). Elles ont été calculées **après** l'unique évaluation sur le test, à partir des matrices de
confusion par graine déjà enregistrées (`python scripts/ordinal_metrics.py` →
`results/week4/ordinal_metrics.csv`) ; aucun modèle n'a été relancé et aucune décision n'en dépend. Le modèle
final se trompe sur 40 % des images, mais de deux grades ou plus sur 5,7 % seulement (référence : 36,4 %), et
son kappa passe de 0,33 à 0,84.

![Figure 4 — Macro-F1 de validation en fonction du temps d'époque stable pour chaque configuration de la semaine 3 (points), et F1 de test des modèles de référence et final (étoiles).](../results/figures/fig3_accuracy_vs_time.png)

## 7.4 Ablation (A7.6, figure 5)

`scripts/week4_ablation.py` : à partir de `configs/optimized.yaml`, **une optimisation désactivée à la fois**
(plus une combinaison clairement définie), 3 graines, même session GPU, la configuration complète relancée comme
référence.

| Variante | Désactivé | Époque stable (s) | Ralentissement | Pic mémoire GPU (Mo) | Macro-F1 val. |
|---|---|---|---|---|---|
| `full` | rien | 4,35 ± 0,03 | 1,00× | 3 357 | 0,576 ± 0,015 |
| `amp_off` | précision mixte (fp32) | 19,73 ± 0,03 | **4,54×** | 7 386 | 0,554 ± 0,054 |
| `channels_last_off` | disposition NHWC | 5,70 ± 0,00 | **1,31×** | 3 354 | 0,578 ± 0,017 |
| `resident_off` | données résidentes sur GPU (+ précalcul) | 5,33 ± 0,04 | **1,23×** | 1 880 | 0,566 ± 0,020 |
| `precompute_off` | prétraitement calculé une seule fois | 5,10 ± 0,01 | **1,17×** | 2 648 | 0,576 ± 0,015 |
| `fused_adamw_off` | optimiseur fusionné | 4,40 ± 0,00 | 1,01× | 3 334 | 0,553 ± 0,025 |
| `cudnn_benchmark_off` | autoréglage de cuDNN | 4,34 ± 0,00 | 1,00× | 3 334 | 0,576 ± 0,015 |
| `input_pipeline_off` | résidence **et** prétraitement GPU (CLAHE CPU dans les workers) | 16,09 ± 0,07 | **3,70×** | 1 877 | 0,566 ± 0,020 |

![Figure 5 — Ablation à partir de la configuration finale (moyenne ± écart-type sur 3 graines).](../results/figures/fig4_ablation.png)

- **L'AMP est la plus grande contribution isolée (4,54×) et divise la mémoire par deux (7,4 → 3,4 Go).** Le
  profil montre pourquoi : le pas est limité par le calcul, et le fp16 est le seul moyen d'utiliser les Tensor
  Cores du T4 (65 TFLOPS en fp16 contre 8 TFLOPS en fp32). En semaine 3, quand le run était limité par
  l'entrée, l'AMP seule n'apportait rien (8,20 contre 7,83 s) : la même optimisation vaut 0× ou 4,5× selon
  l'endroit où se trouve le goulot.
- **`channels_last` 1,31×** : sans lui, cuDNN insère des conversions NCHW↔NHWC autour de chaque convolution sur
  Tensor Cores. Ce gain n'est valable que sous Linux : sous Windows, la même option rend le pas 3,7× *plus
  lent* (section 7.6).
- **Données résidentes 1,23× et précalcul 1,17×** : ils suppriment le prétraitement GPU à chaque époque
  (23,7 ms/pas dans le profil) et les copies ; avec un prétraitement CPU à la place (`input_pipeline_off`,
  3,70×), le cœur Colab unique redevient le goulot. Coût : +1,5 Go de mémoire GPU, acceptable sur 16 Go.
- **L'AdamW fusionné (1,01×) et le benchmark cuDNN (1,00×) n'apportent rien de mesurable.** L'optimiseur
  représente 2,1 % d'un pas (Amdahl : même un optimiseur infiniment rapide donnerait ≤ 1,02×). Pour cuDNN, les
  heuristiques par défaut choisissent déjà les mêmes kernels pour ces formes ResNet standard ; l'autoréglage ne
  fait qu'allonger l'époque froide. Les deux sont conservés (sans danger), mais nous ne revendiquons aucun gain.
- **La qualité est inchangée par les optimisations de vitesse, et certaines sont identiques au bit près.**
  `full`, `precompute_off` et `cudnn_benchmark_off` donnent *exactement* le même F1 par graine : le précalcul en
  fp16 ne change rien numériquement. `resident_off` et `input_pipeline_off` sont identiques entre elles — les
  prétraitements GPU et CPU sont exacts au bit près (semaine 2) — et ne diffèrent de `full` que par l'ordre des
  batchs (mélange du DataLoader contre `randperm` sur GPU). `amp_off` et `fused_adamw_off` changent
  l'arithmétique flottante, d'où des résultats différents, pas moins bons, dans la dispersion entre graines
  (graine 42 de `amp_off` : 0,49).

## 7.5 Utilisation des ressources (figure 6)

![Figure 6 — CPU, GPU et mémoire au cours du temps : référence (machine L) et run final (machine C).](../results/figures/fig5_resources.png)

La référence utilise le CPU à environ 55 % en moyenne, avec de grands creux (les workers attendent le décodage),
et n'utilise pas du tout le GPU. Le run optimisé maintient le **GPU à 95 % d'utilisation** en moyenne
(échantillons nvidia-smi de `full_s42`, sur le run entier ; les 99,6 % d'occupation du profiler ne couvrent que
les pas d'entraînement ; les creux correspondent à la passe de validation et aux sauvegardes de checkpoints),
avec jusqu'à 3,9 Go de mémoire GPU (vue du pilote) et 2,3 Go de RAM hôte ; le cœur CPU unique ne fait que
lancer les kernels.

## 7.6 Portabilité : la configuration figée sur la RTX 4070 Laptop

`configs/optimized.yaml`, inchangée, entraînée sur la machine L (Windows 11, torch 2.14.1, cuDNN 9.24) avec les
graines 42 à 44 (`results/optimized_rtx*/`), puis la même avec seulement `channels_last` désactivé
(`configs/exp_channels_last_off.yaml`, `results/optimized_rtx_nocl*/`). Moyennes ± écarts-types tirées de
`results/tables.md` (section Portability) :

| Machine / configuration | Époque stable (s) | Img/s à l'entraînement | 5 époques, temps réel (s) | Macro-F1 val. |
|---|---|---|---|---|
| T4 Colab, Linux, config figée (`optimized*`) | 4,58 ± 0,12 | 484 | 26,1 ± 1,7 | 0,572 ± 0,022 |
| RTX 4070 Laptop, Windows, config figée | **13,22 ± 0,07** | 157 | 75,4 ± 2,2 | 0,570 ± 0,032 |
| RTX 4070 Laptop, Windows, sans `channels_last` | **3,83 ± 0,02** | 575 | 31,3 ± 2,3 | 0,588 ± 0,027 |

La qualité se reproduit (F1 de validation 0,570 contre 0,572, exactitude 0,581 sur les deux), mais la
configuration figée est **2,9× plus lente sur la RTX que sur le T4**, alors que la RTX est le GPU le plus
rapide. Un nouveau profilage a localisé la cause (`benchmarks/bench_channels_last.py` : pas d'entraînement de la
configuration finale sur des données déjà sur le GPU, puis une couche BatchNorm seule ; même portable, même GPU,
mêmes torch 2.14.1 et cuDNN 9.24, seul le système d'exploitation change ;
`results/rtx4070/channels_last_{windows,wsl}.json`) :

| Même portable, même GPU | Pas, AMP + `channels_last` | Pas, AMP, NCHW | Effet de `channels_last` | BatchNorm fp16 NHWC, cuDNN / natif | Batch norm dans le pas |
|---|---|---|---|---|---|
| Windows 11 | 154 img/s | 570 img/s | **0,27×** | 131,4 / 16,6 ms | 341 ms sur 406 de GPU (84 %) |
| WSL2 Ubuntu (Linux) | 774 img/s | 576 img/s | **1,34×** | 16,6 / 16,6 ms | 16 ms sur 82 de GPU (20 %) |

Sous Windows, cuDNN exécute la batch norm NHWC avec des kernels génériques (`bn_fw_tr_1C11_singleread`,
`bn_bw_1C11_singleread`), 8× plus lents que le kernel propre à PyTorch sur le même tenseur ; sous Linux, il
utilise les kernels `batchnorm_*_nhwc_semiPersist`, les mêmes que sur le T4
(`results/week4/profile_optimized/kernels.csv`). Les tenseurs sont en NHWC dans les deux cas, l'optimisation de
disposition est donc correcte en elle-même ; ce qui change, c'est le kernel de bibliothèque fourni par la
plateforme. Remplacer cuDNN 9.24 par 9.27, ou PyTorch 2.14.1 par 2.11.0, sous Windows n'a pas changé le choix
du kernel (runs exploratoires, non conservés dans `results/`). Deux conséquences : (1) **`channels_last` dépend
de la plateforme** : ×1,31 sur le T4 et ×1,34 sur la RTX sous Linux, ×0,27 sur la même RTX sous Windows ;
(2) sans `channels_last`, la RTX s'entraîne 1,2× plus vite par époque stable que le T4 (3,83 contre 4,58 s),
mais son époque froide est plus longue (11,3 contre 5,1 s, non étudié), le temps réel sur 5 époques reste donc
supérieur à celui du T4. Ces chiffres sur RTX mêlent GPU et système d'exploitation et ne constituent pas un
classement de GPU.

## 7.7 Représentation d'entrée : avec ou sans CLAHE (validation seulement)

Le défi de refonte demande si le rehaussement du contraste affecte la qualité et le temps d'exécution.
`configs/exp_clahe_off.yaml` est `configs/optimized.yaml` avec un seul changement, `preprocess.clahe: false`
(même découpage, ResNet-18, 320 px, 5 époques). Les deux variantes ont été entraînées avec les graines 42 à 44
dans la **même session** sur la machine K, graine par graine, le cache d'images étant construit au préalable
(`notebooks/final_checks_kaggle.ipynb`, `results/week4/input_repr.csv`, `input_repr_runs.csv`). Seul l'ensemble
de validation est utilisé.

| Variante (machine K, 3 graines) | Macro-F1 val. | Exactitude val. | Époque stable (s) | Préparation (s) |
|---|---|---|---|---|
| Avec CLAHE (= configuration finale) | 0,576 ± 0,032 | 0,584 ± 0,025 | 4,64 ± 0,55 | 2,28 ± 1,13 |
| Sans CLAHE | 0,567 ± 0,012 | 0,575 ± 0,009 | 4,68 ± 0,33 | 1,02 ± 0,02 |
| Différence appariée, sans − avec | **−0,009 ± 0,021** | −0,010 | — | — |

- **Qualité : aucun effet mesurable.** Graine par graine, retirer le CLAHE change le F1 de +0,014, −0,016 et
  −0,025 : des signes opposés, et une moyenne plus petite que la dispersion entre graines (0,032 avec CLAHE).
  Avec trois graines, nous ne pouvons pas détecter une différence inférieure à environ 0,03 de F1 ; la
  conclusion honnête est donc « pas d'effet avec ce budget », et non « le CLAHE est inutile ». Une raison
  plausible : le ResNet-18 pré-entraîné sur ImageNet, avec sa normalisation par canal et sa batch norm,
  s'adapte déjà aux différences de contraste que le CLAHE vise à supprimer.
- **Temps d'exécution : presque gratuit dans la version finale.** Le CLAHE est précalculé une fois sur le GPU
  (≈ 0,6 s de préparation : 1,63 contre 1,00 s pour les graines 43 et 44 ; la graine 42 inclut aussi la
  première initialisation de CUDA/cuDNN) et ne coûte rien par époque. Il représentait 2,3 % de l'époque de la
  référence CPU (section 4), et le prétraitement GPU dont il fait partie prenait 23,7 ms par pas lorsqu'il
  était recalculé à chaque pas (section 7.2) ; c'est le précalcul qui rend la question sans objet pour la
  vitesse.
- **Décision.** La configuration figée conserve le CLAHE : rien ne justifie de le retirer et le jeu de test a
  déjà été utilisé, aucun changement de configuration ne découle donc de cette vérification. Les temps d'époque
  stable sur K varient plus que sur C (± 0,3–0,6 s contre ± 0,03 s) et ne servent à aucune affirmation de
  vitesse. La même configuration et la même graine donnent aussi un F1 légèrement différent sur K et sur C
  (graine 42 : 0,542 contre 0,563 dans l'ablation), le non-déterminisme entre sessions discuté en section 9 ;
  c'est pourquoi les deux variantes ont été lancées dans la même session.

# 8. Discussion et analyse critique

**Pourquoi certaines étapes ont-elles plus profité que d'autres ?** Le travail pixel par pixel, massivement
parallèle (canal vert 102×, étirement de contraste 37,5×, normalisation), gagne le plus ; les opérations de
voisinage avec réutilisation des données gagnent moins, sauf si elles sont écrites pour le GPU (médian : 2,6×
avec `unfold` de torch, 22,4× avec un kernel CuPy sur mesure). Le chargement a gagné le plus, et **pas grâce au
GPU** : le décodage était redondant, le meilleur « kernel » consistait donc à ne pas le relancer (1 807×). Le
décodage JPEG sur GPU n'a atteint que 4,4×.

**Des surcoûts ont-ils réduit les gains ?** Oui, à deux endroits mesurés en semaines 2 et 3 : le surcoût de
lancement des kernels rendait le petit CNN de référence limité par le lancement (les graphes CUDA ont donné
1,64× sur lui, rien sur ResNet-18, dont les 351 kernels par pas durent en moyenne 388 µs) ; et les transferts,
jusqu'à ce que les données soient résidentes : 21,3 Mio par pas ne prennent que 1,85 ms sur le PCIe, mais le
prétraitement GPU par pas qui suivait prenait 23,7 ms.

**Le goulot s'est-il déplacé ?** Quatre fois : décodage JPEG (CPU) → CNN sur CPU (après le cache) →
prétraitement CPU dans le chargeur à un cœur (après le passage au GPU) → prétraitement GPU (après le
prétraitement sur GPU, semaine 3) → **calcul GPU des convolutions, batch norm et pooling** (aujourd'hui,
inactivité 0,4 %).

**Les gains isolés se retrouvent-ils de bout en bout ?** Seulement en partie, comme le prévoit Amdahl
(sec. 7.1) : 1 807× sur le chargement sont devenus 1,53× de bout en bout sur la machine L. Des accélérations
d'étapes de 6 à 1 800× se combinent en 65× par époque.

**Gains algorithmiques et gains matériels.** Sur le même modèle et la même machine : effet du matériel 25,6× ;
refonte du chemin de données (prétraitement GPU, résidence, précalcul) 2,3× ; précision et disposition mémoire
(AMP, channels_last) 2,3× ; le cache est algorithmique et aide la référence CPU autant que le GPU. Le changement
de modèle coûte un facteur 3,1 en vitesse et rapporte +0,28 de macro-F1 sur le test.

**Qualité de classification.** Le gain de macro-F1 vient de la **refonte du modèle et de l'entrée** (ResNet-18
pré-entraîné : +0,20 de F1 de validation à 224 px, planification cosinus : +0,07, 320 px : +0,018), et non de
l'exécution sur GPU : l'ablation montre que les optimisations de vitesse laissent le F1 inchangé, au bruit près.
Les changements de prétraitement ont préservé les structures de la rétine : le CLAHE sur GPU est identique au
bit près à celui d'OpenCV, et la résolution plus élevée a aidé précisément parce que les lésions
(micro-anévrismes, exsudats) sont petites. L'évaluation finale a utilisé des données jamais employées pour la
sélection.

**Compromis d'ingénierie.** Plus de mémoire GPU (3,4 Go, contre 0,9 Go pour le CNN ; 7,4 Go sans AMP) ; un
cache disque de 0,45 à 0,92 Go ; du code CLAHE GPU sur mesure (plus complexe, CUDA uniquement ; le chemin CPU
est conservé et sélectionnable). Portabilité : la conception à données résidentes exige que le jeu de données
tienne en mémoire GPU (ce ne serait pas le cas à 300 000 images, environ 45 Go en uint8 : la bonne conception
serait alors cache + prétraitement GPU à la volée + prefetching). Sur un GPU au débit fp32 plus élevé par
rapport au fp16 (ou sans Tensor Cores), l'AMP gagnerait moins ; sur une machine à nombreux cœurs CPU, la
référence CPU serait environ 2,3× plus rapide et notre accélération plus petite (machine L : 86 s contre 285 s
par époque de référence). **La même stratégie serait-elle rentable ailleurs ? Mesuré pour une option
(section 7.6) :** `channels_last` gagne 1,31× sur le T4 et 1,34× sur la RTX 4070 sous Linux, mais coûte 3,7×
sur la même RTX sous Windows, où cuDNN n'a pas de kernel de batch norm NHWC rapide. Une optimisation de
disposition mémoire est un pari sur les kernels que fournit la plateforme, elle doit donc être re-mesurée sur
chaque cible ; la configuration figée est le bon choix pour Linux, pas pour Windows. La complexité ajoutée est
justifiée par les gains mesurés de l'AMP, de channels_last, de la résidence et du précalcul ; elle ne l'est
*pas* pour l'AdamW fusionné et l'autoréglage de cuDNN, que nous conservons seulement parce qu'ils ne coûtent
rien.

# 9. Limites et menaces pour la validité

- **Jeu de données.** 2 999 images (2 099 pour l'entraînement) d'une seule source ; des classes presque
  équilibrées ne reflètent pas la prévalence clinique ; le jeu de test compte 450 images (environ 90 par grade),
  une image vaut donc 0,2 % d'exactitude et l'écart-type entre graines (0,02) est du même ordre que les
  différences que nous discutons. Les résultats ne disent rien sur la sécurité clinique ni sur d'autres caméras
  ou hôpitaux ; il s'agit d'un benchmark pédagogique, pas d'un dispositif de diagnostic.
- **Deux machines (plus K pour les vérifications).** Les tableaux par étape (machine L) et de bout en bout
  (machine C) ne sont pas comparables entre eux ; chaque accélération citée compare des runs d'une même machine.
  La machine K (Kaggle) n'a exécuté que la suite de tests et la vérification du CLAHE (section 7.7), une
  comparaison de qualité au sein d'une session. Le cœur CPU unique de la machine C rend la référence CPU
  faible : la même époque de référence prend 86 s sur le CPU à 8 cœurs de la machine L contre 285 s ici ; face à
  un CPU multicœur, le ratio serait donc environ 3,3× plus petit (une estimation, pas une mesure).
- **Portabilité.** La configuration finale n'a été relancée que sur une autre machine (section 7.6). Là, les
  chiffres Windows et Linux diffèrent par le système d'exploitation, pas par le GPU ; la comparaison T4 contre
  RTX diffère aussi par le système et la version de PyTorch, elle appuie donc la conclusion sur `channels_last`,
  pas un classement de GPU.
- **État du matériel.** Colab attribue une VM différente à chaque session ; l'horloge SM du T4 indiquait
  825 MHz en P0 après chauffe (la limitation de puissance ou de température est courante sur Colab). C'est pour
  cette raison que l'ablation relance sa référence dans la même session ; les chiffres des semaines 3 et 4 pour
  la même configuration diffèrent de 5 % (4,58 contre 4,35 s).
- **Mesure.** Le profiler ajoute environ 18 % à un pas ; les proportions sont robustes, les temps absolus
  profilés ne le sont pas. Référence CPU de bout en bout : 2 répétitions seulement (285 s/époque) ; les temps
  totaux sur 5 époques sont extrapolés de runs de 2 époques (préparation + froide + 4 × stable). Le chiffre du
  premier run (≈ 10,6×, section 7.1) combine la préparation avec construction du cache d'un run et les temps
  d'une autre session Colab ; il n'a pas été mesuré en un seul run.
- **Métriques a posteriori.** L'exactitude à un grade près et le kappa à pondération quadratique (section 7.3)
  ont été ajoutés après l'évaluation sur le test, à partir de ses matrices de confusion enregistrées ; ils
  décrivent les mêmes prédictions et n'ont servi à aucun choix.
- **Numérique et graines.** L'AMP et l'AdamW fusionné changent les résultats en virgule flottante ;
  l'entraînement GPU avec `cudnn_benchmark` peut être non déterministe (en semaine 3, ± 0,02 de F1 entre des
  configurations identiques). Trois graines établissent des tendances, pas une significativité statistique pour
  des différences inférieures à environ 0,03 de F1.
- **Sélection.** Une vingtaine de configurations ont été comparées sur les mêmes 450 images de validation ; le
  résultat de test (supérieur à la validation) ne suggère pas de sur-apprentissage, mais n = 450 limite ce qu'il
  peut montrer.
- **Modèle de référence entraîné sur GPU pour ses métriques de test** (même configuration, fp32, prétraitement
  CPU) : seul le matériel change ; la semaine 3 a montré que le matériel ne change pas ce que le modèle apprend
  au-delà du bruit entre graines.

# 10. Conclusion et travaux futurs

Mesurer d'abord a changé chaque décision : la cible évidente (déplacer le CNN sur GPU) n'était pas le premier
goulot ; c'était le décodage JPEG, et un cache CPU l'a supprimé. Chaque optimisation suivante n'a payé qu'une
fois le goulot arrivé sur elle (AMP : 0× quand l'entrée limitait, 4,5× une fois limité par le calcul). Le
pipeline final est **60,7× plus rapide de bout en bout** que la référence sur la même machine une fois le cache
d'images en place (≈ 10,6× au tout premier run, qui le construit), **double presque le macro-F1 de test
(0,31 → 0,59)**, occupe le GPU 99,6 % de chaque pas d'entraînement (95 % sur le run entier, validation et
checkpoints compris), et chaque affirmation s'appuie sur un fichier de `results/`.

Travaux futurs, d'après le profil restant : (1) remplacer le max-pool du stem (12,5 % du temps GPU ; son
backward NHWC est lent sur le T4) par une convolution avec pas, ou tester un pooling NCHW à l'intérieur du
modèle NHWC ; (2) fusionner batch norm + ReLU + addition (35 % du temps GPU est limité par la mémoire) avec
`torch.compile` à cette résolution, en mesurant le coût sur l'époque froide ; (3) optimiser l'inférence seule
(TensorRT / export fp16) ; (4) une fonction de perte ordinale, puisque les erreurs sont entre grades voisins ;
(5) le protocole complet (mesure de bout en bout, ablation) sur la RTX 4070 sous Linux (WSL2) : la section 7.6
n'a relancé que la configuration finale et isolé l'effet de `channels_last` ; (6) les représentations d'entrée
pas encore testées : un recadrage qui préserve les proportions (le redimensionnement carré transforme le disque
du fond d'œil en ellipse sur 68 % des images, `report/week1_report.md`) et une entrée en canal vert.

# 11. Reproductibilité

Code : `README.md` liste toutes les commandes. La semaine 4 s'exécute sur un T4 Colab avec
`notebooks/week4_colab.ipynb` :

```
python scripts/download_data.py                      # FDR26 depuis Zenodo, MD5 vérifié
python -m pytest tests -q                            # équivalence CPU/GPU, prefetcher
python benchmarks/profile_gpu.py --config configs/optimized.yaml        # sec. 7.2
python benchmarks/profile_gpu.py --config configs/exp_resident_off.yaml --no-epochs
python scripts/week4_ablation.py --seeds 42,43,44                       # sec. 7.4
python scripts/week4_test_eval.py                                       # sec. 7.3 (une fois)
python scripts/ordinal_metrics.py                                       # sec. 7.3 (kappa)
python benchmarks/benchmark_end_to_end.py --only optimized_gpu --epochs 2 --repeats 3
python benchmarks/benchmark_end_to_end.py --only baseline_cpu --epochs 2 --cpu-repeats 2
python scripts/make_figures.py                                          # figures + results/tables.md
```

Vérifications finales sur un T4 Kaggle (machine K), `notebooks/final_checks_kaggle.ipynb` : la suite de tests,
**44 réussis, 0 échec** (`results/logs/pytest.log`, dont les tests d'équivalence CPU/GPU, CuPy et prefetcher),
et les runs avec et sans CLAHE de la section 7.7.

Portabilité (section 7.6), sur le portable RTX 4070 :

```
# graine 42 montrée ; répéter avec --seed 43 --run ..._s43 et --seed 44 --run ..._s44
python src/train.py --config configs/optimized.yaml --device cuda --run optimized_rtx --seed 42
python src/train.py --config configs/exp_channels_last_off.yaml --device cuda --run optimized_rtx_nocl --seed 42
# sous Windows, puis la même commande sous WSL2 avec --out .../channels_last_wsl.json
python benchmarks/bench_channels_last.py --out results/rtx4070/channels_last_windows.json
python scripts/make_figures.py --only tables,metrics_json
```

# Annexe — Réponses aux points de contrôle (A7.9) et questions de soutenance (8E)

**Accélération d'une étape de 30× mais de 3× de bout en bout ?** Si l'étape représente une fraction p du run,
S = 1/((1 − p) + p/30) ; S = 3 donne p ≈ 0,69 : les 31 % restants sont intacts et plafonnent le résultat à
1/0,31 ≈ 3,2×. Notre propre cas : chargement 1 807× avec p = 0,654 → borne de 2,89×, 1,53× mesuré, construction
du cache comprise.

**Quelle optimisation a le moins aidé par rapport aux attentes ?** L'autoréglage de cuDNN et l'AdamW fusionné
(1,00×, 1,01×). Le profiler l'explique : l'optimiseur représente 2,1 % d'un pas, et les heuristiques de cuDNN
choisissent déjà les kernels implicit-GEMM fp16 NHWC que l'autoréglage choisirait. Plus tôt, le prefetcher
(aucun gain : la copie uint8 qu'il masque faisait < 2 % d'un pas).

**Soutenance, six questions.** (1) Goulot principal : décodage JPEG + redimensionnement, 65,4 % de l'époque de
référence (cProfile, `profile_stages.json`). (2) Plus grande amélioration de bout en bout : le passage de
l'entraînement sur GPU, 25,6× par époque stable pour le même modèle avec le cache déjà en place
(200,3 s → 7,8 s, section 7.1) ; puis la précision mixte, la plus grande contribution à l'intérieur de la
configuration finale (4,54× dans l'ablation). Le cache a supprimé le premier goulot, mais seul il ne donne que
1,53× de bout en bout (5 époques CPU, machine L). (3) Moins que prévu : le prefetcher, l'AdamW fusionné,
l'autoréglage de cuDNN, et l'AMP quand l'entrée limitait. (4) Qualité : macro-F1 de test 0,313 → 0,590 (kappa à
pondération quadratique 0,33 → 0,84, 94 % à un grade près), grâce à la refonte du modèle et de l'entrée, pas aux
optimisations de vitesse (ablation). (5) Goulot restant : le calcul GPU — convolutions 50 %, batch norm 19 %,
élément par élément 17 %, max-pool 12,5 % ; GPU inactif 0,4 %. (6) Reproductible ailleurs : l'exactitude des
calculs (prétraitement identique au bit près, métriques de test dans le bruit entre graines), la succession des
goulots et le raisonnement d'Amdahl ; dépendant du matériel : les temps absolus, le ratio de 65× (CPU Colab à
1 cœur), l'ampleur du gain de l'AMP (Tensor Cores du T4), la marge mémoire pour les données résidentes ; et
dépendant de la plateforme, mesuré : `channels_last` (×1,31 sur le T4, ×1,34 sur la RTX sous Linux, ×0,27 sur
la même RTX sous Windows, section 7.6). La qualité de classification s'est reproduite sur la RTX (F1 de
validation 0,570 contre 0,572).
