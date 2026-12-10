# table_profil

Tables de génération de profils dE/dx de fragments de fission pour la TPC T2F, et générateur de référence.

Pour un noyau donné par **(Z, A, KE, u)** — numéro atomique, masse (après émission des neutrons), énergie cinétique
(MeV) et direction dans le repère du détecteur — le générateur produit un profil de charge le long de la trace (un
nombre par nœud, du vertex vers la fin) **qu'un classifieur ne distingue pas d'un profil reconstruit** par
`reco_profil`. Pour un événement de fission, on appelle le générateur deux fois, une fois par fragment.

Ce dossier contient tout ce qu'il faut pour **reconstruire les tables** (§3), **les utiliser** (§5) et **les valider**
(§6). L'étude qui a conduit à la méthode (variantes, tests, résultats intermédiaires) est dans `../table_etude` (§8).
**La référence est ce dossier** : une modification faite dans `table_etude` ne change pas les tables.

---

## 1. Principe

Un profil reconstruit = **forme moyenne** (fonction de Z et de l'énergie) + **fluctuations** (bruit d'ionisation,
électronique, reconstruction), corrélées le long de la trace et différentes au vertex, dans le corps et à la fin.

* **Forme moyenne** : mesurée Z par Z sur les profils reconstruits (fichier de simulation étiqueté), dans une
  coordonnée par nucléon x = r/A (cm/u) où les profils d'un même Z se superposent quand on les place par leur énergie.
  Elle est prolongée là où les données manquent (grand KE/A, côté vertex) et extrapolée pour les Z rares (30–33,
  65–68).
* **Fluctuations** : jamais modélisées par une loi ; elles sont **prises dans de vrais profils** (les « donneurs »),
  découpées en segments, recollées par une covariance mesurée et remises à l'échelle du noyau généré. Le classifieur ne
  peut donc pas apprendre une signature du modèle de bruit.
* **Longueur et fin de trace** : tirées dans les profils réels de même région en énergie, même inclinaison et même
  phase de grille.

La **vérité de simulation** (Z, A, KE) ne sert qu'à construire et valider les tables. Le fichier source est la
simulation complète GEF (²⁵²Cf) → Geant4 → drift → `reco_profil` : `../reco_profil/reco_output/reco_pad5mm_200k.h5`
(198 576 événements, un fragment étiqueté retenu par événement, comme dans les données réelles).

**Énergie** : partout, l'énergie est l'**énergie apparente par nucléon** ε = W·Q/A (MeV/u), Q étant la charge totale
du profil (e⁻) et W l'énergie moyenne par paire. Le défaut d'ionisation n'est pas retiré des traces ; on a vérifié que
KE/A de GEF et ε des profils reconstruits ont la même distribution par Z (écart < 0,5 %). Le générateur prend donc
**Q = KE·10⁶ / W**.

---

## 2. Organisation du dossier

```
table_profil/
├── README.md               ce fichier
├── CMakeLists.txt          compilation de build_tables (dépend de ../drift : lecture HDF5 et du .cfg)
├── construire_tables.sh    chaîne complète de construction des tables (§3)
├── tables.cfg              configuration de la chaîne (clé = valeur, toutes les clés sont lues)
├── valide.cfg, gen.cfg, gef_entrees.cfg, visu.cfg   configurations des validations et de la visualisation (§6)
├── src/, inc/              code C++ de build_tables
├── py/                     scripts Python (construction, générateur, validation)
├── build/                  compilation (non suivi par git)
└── tables/                 sorties (non suivi par git)
    ├── mesures/            fichiers intermédiaires de construction
    ├── generation/         LES TABLES (à transmettre)
    ├── reserve/            fragments de la réserve de validation
    └── validation/, gen_gef/   sorties des validations
```

| Fichier | Rôle |
|---|---|
| `src/build_main.cpp` | programme `build_tables` : lecture du cfg, étapes `mesures` et `tables` |
| `src/reco_file.cpp` | lecture du fichier HDF5 de `reco_profil` |
| `src/etude_select.cpp` | sélection des fragments, réserve, ancrage fin |
| `src/etude_residus.cpp` | profils moyens par Z, ancrage total, résidus |
| `src/etude_gardefou.cpp` | exclusion des profils aberrants |
| `src/etude_fin.cpp` | étape `mesures` : profils moyens, fins et couverture par Z |
| `src/etude_recomb.cpp` | normalisation, prolongement du profil moyen, Z hors bornes, écriture des tables et de la réserve |
| `py/etude_tables.py` | modèle analytique des tables de perte d'énergie (LG, SRIM, G4) |
| `py/etude_trace11.py` | lois en Z, prolongement du profil moyen, ingrédients des Z hors bornes |
| `py/tables_profil.py` | lecture des tables et générateur de référence (`refus`, `tirage`, `assemblage`) |
| `py/gen_profil.py` | génération pour un fichier de noyaux |
| `py/test_reference.py` | vérification d'un assemblage sur les cas de référence |
| `py/valide_reserve.py` | validation sur la réserve (test adversarial) |
| `py/etude_adverse.py` | test adversarial (classifieur réel / généré) |
| `py/gef_entrees.py` | fichier de noyaux depuis un fichier GEF |
| `py/etude_gef.py` | passage d'une population GEF au crible du domaine (sans générer) |
| `py/visu_generateur.py` | fenêtre interactive : génération d'un profil et profils réels voisins (§6.4) |

Les fichiers C++ gardent leur nom d'origine (`etude_*`) pour qu'on retrouve leur histoire dans `table_etude`.

---

## 3. Construire les tables, pas à pas

### 3.1 Commande

```
cd T2F/analysis/table_profil
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release      # une fois
cmake --build build
./construire_tables.sh tables.cfg
./build/build_tables tables.cfg etape=tables reserve=2     # réserve de validation (§6.1)
```

La chaîne dure une quinzaine de secondes. Chaque étape a son journal (`tables/log_*.txt`, tout est aussi dans
`tables/construire_tables.log`) ; la chaîne s'arrête à la première erreur en affichant la fin du journal, et efface
avant chaque étape les fichiers qu'elle va réécrire (aucun ancien fichier ne peut passer pour un nouveau). La version
du code (commit git, suffixe `-modifie` si un fichier du dossier n'est pas commité) est écrite dans
`tables/generation/version_code.txt` : **commiter avant de construire des tables à transmettre**.

`build_tables` refuse toute clé inconnue du cfg et toute valeur hors domaine. Une clé peut être remplacée sur la ligne
de commande (`cle=valeur`).

### 3.2 Les étapes

**Étape 1 — `build_tables`, `etape = mesures`** (→ `tables/mesures/`)

1. *Sélection* (`etude_select.cpp`) : fragments étiquetés, contenus, un seul par événement (`one_fragment = 1`, tiré
   au hasard), θ ≤ `theta_cible_max` (80°, angle à l'axe y, normale à la cible) et inclinaison ≤ `incl_max` (75°,
   angle au plan des pads). **Réserve** : les événements d'indice i (ordre du fichier) tels que
   i % `reserve_modulo` == `reserve_reste` (10 et 9 : 10 % des événements) sont exclus de tout (`reserve = 1`).
2. *Ancrage total* (`etude_residus.cpp`) : chaque profil est placé en x = r/A ; le vertex x₀ est l'abscisse où
   l'intégrale du profil moyen de son Z, depuis la fin, vaut Q/A ; l'origine x = 0 est l'abscisse où cette intégrale
   vaut Q_ref = eps_ref·10⁶/W (eps_ref = 0,2 MeV/u). Profil moyen et ancrage sont itérés (`ancrage_iter`). Le profil
   moyen est calculé sur une grille fine (pas δ/A_moy/`mu_sous_pas`), un point n'étant défini que s'il a au moins
   `n_min_pt` profils ; les « cases » (pas δ/A_moy) portent la moyenne et l'écart-type du résidu r = q − μ. Seuls les Z
   ayant au moins `n_min` profils ont un profil moyen mesuré (Z 34 à 64).
3. *Garde-fou* (`etude_gardefou.cpp`) : χ² de chaque profil à son profil moyen ; seuil en ln χ² = médiane +
   `k_aberrant` × 1,4826 × écart absolu médian ; les profils au-delà (≈ 0,04 %) sont exclus, puis profils moyens et
   résidus sont recalculés.
4. *Mesures* (`etude_fin.cpp`) : profil moyen en fonction de ε (`mu_eps.txt`, `mu_fin.txt`), position de fin et sa
   distribution par Z (`fin_z.txt`, `fin_phase.txt`), couverture en KE/A par Z (`couverture.txt`), corps et vertex
   par case (`vertex_cases.txt`, `vertex_g.txt`).

**Étape 2 — `py/etude_tables.py` : pertes d'énergie** (→ `mesures/tables_modele.txt`)

Les tables de perte d'énergie (`dedx_dir`, jeux `LG`, `Srim`, `G4`, fichiers `dedx_Z<Z>.dat`, KE/A décroissant) ne
sont utilisées **que pour la forme en énergie**, jamais pour leur valeur absolue. Modèle ajusté sur les trois jeux
ensemble, entre `dedx_emin` = 0,2 et `dedx_emax` = 2 MeV/u :

&nbsp;&nbsp;&nbsp;&nbsp;ln S(Z, ε) = n(jeu, Z) + F(u, v),&nbsp;&nbsp;u = ln(Z/47),&nbsp;&nbsp;v = ln(ε/0,5),&nbsp;&nbsp;F polynôme de degré `dedx_degre` = 3

Les constantes n(jeu, Z) absorbent la normalisation propre à chaque jeu et chaque Z : seul F (une forme commune) sert
ensuite, en **rapport** S(ε₂)/S(ε₁). Le script teste aussi le modèle sur les données (`tables_tests.txt`,
`etude_tables.pdf`) : pour prolonger un profil vers les grands KE/A, l'erreur au bout de la zone testée est 2,1 % en
loi de puissance, 0,55 % avec F, 0,22 % avec la forme d'un Z voisin mesuré ; pour passer d'un Z à l'autre, F fait
moins bien que les lois en Z du §3.2 étape 3, et n'est donc pas utilisé pour cela.

**Étape 3 — `py/etude_trace11.py` : lois en Z et prolongement** (→ `mesures/prolongement_etiquetes.txt`,
`mesures/ingredients_hors.txt`)

Chaque Z est mis sur une grille commune en ε (échelle log). Pour chaque ε, les quantités sont reliées d'un Z à l'autre
par des lois locales (sur les 6 Z les plus proches) :

* ln μ : **L1ln**, linéaire en ln Z (loi de puissance en Z) ;
* moyenne et écart-type du corps rapportés à μ (mb/μ, sb/μ) : **L1**, linéaires en Z ;
* position médiane de fin x_fin : **L1inv**, linéaire en 1/Z, pondérée par 1/erreur².

Ces lois ont été choisies en cachant les 4 Z de chaque bord et en prédisant ceux-ci (§8).

*Prolongement côté vertex des Z mesurés* (`prolongement_etiquetes.txt`) : au-delà du dernier point mesuré (au moins
`n_min_pt` profils, ligne `E`), ln μ est prolongé pas à pas en ε jusqu'à `prolongement_marge` × KE/A maximum du Z
dans les données (défaut 1,1). Méthode **hybride** (`prolongement = hybride`) : l'accroissement de ln μ d'un pas au suivant
est celui du Z mesuré plus léger le plus proche (à 6 Z au plus) qui est défini à ce ε ; à défaut, celui du modèle F
de l'étape 2. mb/μ et sb/μ sont gardés constants. Le raccord est continu.

*Z hors de l'ensemble étiqueté* (`z_hors` = 30–33 et 65–68 ; `ingredients_hors.txt`) : seuls les Z 34 à 64 ont
assez de profils (`n_min`) ; les autres sont trop rares. Leurs ingrédients sont prédits par les lois ci-dessus,
ajustées sur **tous** les Z étiquetés, puis prolongés de la même façon jusqu'à `eps_max_hors` (2 MeV/u). Pour Z ≤ 33,
aucun Z mesuré plus léger n'existe : le prolongement côté vertex vient entièrement du modèle F.

Format des lignes : `F Z x_fin` ; `E Z ε` (fin de la zone mesurée ou prédite) ; `P Z ε x μ mb/μ sb/μ`.

**Étape 4 — `build_tables`, `etape = tables`, `reserve = 1`** (→ `tables/generation/`)

Même sélection, ancrage et garde-fou qu'à l'étape 1, puis :

1. *Prolongement* (`prolonger_mu`) : les profils moyens des Z mesurés sont prolongés avec `prolongement_etiquetes.txt` ;
   les fragments dont le vertex sortait de la zone définie sont réancrés (le journal donne le nombre de profils
   « non définis » avant et après : 0 après). **Le prolongement s'arrête au bout de la grille fine du Z**, qui couvre
   les vertex des fragments de ce Z dans les données : c'est cette grille, et non `prolongement_marge`, qui fixe le KE/A
   maximal accepté par le générateur pour un Z mesuré (refus de code 5 au-delà, environ 1 noyau sur 200 000).
2. *Z hors bornes* (`caches_preparer`) : leur profil moyen est construit depuis `ingredients_hors.txt` ; leurs rares
   fragments sont réancrés. Un Z sans fragment reçoit A_moy de la droite A_moy(Z) des Z étiquetés. Ces Z ne sont
   jamais donneurs et n'entrent dans aucune statistique.
3. *Normalisation* (`construit_norm`) : pour chaque Z et chaque case, moyenne mb et écart-type sb du résidu du corps ;
   résidu normalisé z = (r − mb)/sb ; pour les `extrap_m0` = V = 6 nœuds du vertex, facteurs par tranche
   d'inclinaison : z′ = (z − h)/g.
4. *Écriture des tables* (`etude_tables`, §4) : tous les profils retenus des Z étiquetés sont donneurs.

**Étape 5 — copies** : `tables.cfg`, le modèle des pertes (`modele_pertes.txt`), `prolongement_etiquetes.txt`,
`ingredients_hors.txt` et la version du code sont copiés dans `generation/` ; les donneurs sont compressés.

### 3.3 Ce qu'il faut vérifier dans le journal

* `ancrage total ... reserve = 1 ... evenements ecartes` ≈ 10 % des événements ; `retenus` ≈ 177 000.
* `[prolongement_mu] ... profil moyen non defini sur le fragment : N avant, 0 apres`.
* `[caches] Z = ...` : une ligne par Z de `z_hors`, `x(eps_ref) extrapole` ≈ 0.
* `[tables] ... 39 Z (profils moyens), ~177 000 donneurs (tous complets) ... 39 groupes de fin` et **aucune ligne
  `ATTENTION`** (Z sans groupe de fin ou sans profil moyen).

---

## 4. Format des tables (`tables/generation/`)

Fichiers texte ; chaque fichier commence par un en-tête `#` qui décrit ses colonnes.

| Fichier | Contenu |
|---|---|
| `parametres.txt` | `cle = valeur` : W_eV, eps_ref, Q_ref, delta_cm (pas des nœuds), tranches d'inclinaison, domaine, et toutes les clés de la méthode (segments, raccord, donneurs, fin) |
| `profils_moyens.txt` | par Z, ligne `Z` : statut (0 mesuré, 1 extrapolé), A_moy, x_fin médiane, ε défini, ε max prolongé, grilles ; lignes `F` : grille fine (x, μ) ; lignes `C` : cases (x, mres, sres, mb, sb) |
| `norm_vertex.txt` | tranche, m, g, h pour les nœuds m < V |
| `cellules.txt` | par cellule (tranche, n) : `N` effectif ; `M` moyenne du résidu normalisé (effectif ≥ 30) ; `C` covariance n × n, une ligne par rangée (effectif ≥ `raccord_min`) |
| `fin_groupes.txt` | par Z : largeur dz du groupe de fin, x_fin médiane, bornes b0..b3 des 3 régions en KE/A, effectif |
| `donneurs.txt.gz` | une ligne par donneur : id, événement, Z, A, inclinaison, KE/A, n, rallonge, tranche, dend (mm), complet, ep_ok, lr₁..lr₃ (ln q[n−k]/q[n−k−1]), puis les n valeurs du résidu normalisé (nœud 0 au vertex) |
| `modele_pertes.txt`, `prolongement_etiquetes.txt`, `ingredients_hors.txt`, `tables.cfg`, `version_code.txt` | traçabilité (non lus par le générateur) |

Unités : x en cm/u, μ et q en e⁻/cm, Q en e⁻, ε et KE/A en MeV/u, dend en mm.

---

## 5. Générer un profil, pas à pas

Le générateur de référence est `py/tables_profil.py`. Il est découpé en trois fonctions, et cette séparation est ce
qui permet de valider une autre implémentation (§6.2) :

* `refus(e)` : le noyau est-il dans le domaine ?
* `tirage(e, rng)` : **seule partie aléatoire** ; renvoie tous les choix sous forme explicite (dictionnaire) ;
* `assemblage(e, choix)` : **partie déterministe** ; renvoie le profil et ses flags.

`generer(e, rng, essais)` enchaîne les trois et refait un tirage (au plus `essais` fois) si un choix aléatoire échoue.

Notations : n nœuds, nœud 0 au vertex ; δ = `delta_cm` ; V = `extrap_m0` ; W_r = `raccord_fen` ; pas = 10·δ (mm).
Les numéros [k] renvoient aux commentaires du code.

**[1] Domaine.** Refus si : Z sans profil moyen (hors 30–68) ; |u_y|/|u| < cos(`theta_cible_max`) ; inclinaison hors
des tranches (> `incl_max`) ; KE/A < eps_ref ; Q/A au-delà de l'intégrale du profil moyen prolongé. Inclinaison =
atan2(|u_z|, √(u_x² + u_y²)).

**[2] Ancrage.** Q = KE·10⁶/W. C(x) = intégrale cumulée de μ sur la grille fine depuis son début (trapèzes, arrêt au
premier point non défini). Vertex : x₀ = C⁻¹(Q/A) − C⁻¹(Q_ref) (interpolation linéaire).

**[3] Fin de trace.** Groupe de fin du Z (`fin_groupes.txt`) : donneurs de Z dans [Z − dz, Z + dz]. Région en KE/A
(nombre de bornes b1, b2 ≤ KE/A) et tranche du noyau → classe. L = 10·A·(x₀ − x_fin médiane) ; phase φ = frac(L/pas).
Candidats : donneurs de la classe dont la phase de dend est à moins de w de φ (distance circulaire), w partant de
`fin_phase` et doublant jusqu'à au moins `fin_k_min` candidats ou w ≥ 0,5. Un donneur d est tiré :
n = arrondi((L − dend_d)/pas), dend = L − n·pas, et le statut de rallonge est celui de d. Refus si n < 2.

**[4] Grille.** x_m = x₀ − m·δ/A ; μ_m par interpolation linéaire sur la grille fine ; case b_m = arrondi((x_m − xg₀)/dx).
Tous les nœuds doivent avoir μ et une case définis.

**[6] Donneurs de résidu.** Classes de donneurs complets par (tranche, Z, rallonge). Fenêtre en Z élargie dans
`don_dz_liste` jusqu'à au moins `don_min` donneurs (toutes longueurs) ; on garde ceux dont le résidu normalisé est
complet ; refus s'il en reste moins de `don_k_max`. Les donneurs sont triés par |dend_d − dend| puis par id.

**[5] Segments.** Découpage depuis la fin : segments de longueur tirée dans [`seg_min`, `seg_max`] ; s'il reste au
plus `seg_max` nœuds, ils forment le dernier segment (côté vertex) ; s'il en reste entre `seg_max` + 1 et
`seg_max` + `seg_min` − 1, longueur tirée dans [`seg_min`, reste − `seg_min`]. Pour chaque segment k, un donneur est
tiré parmi les `don_voisins` premiers donneurs (dans l'ordre de [6]) non encore pris qui conviennent : D = n − n_d ;
un seul segment : D = 0 ; segment du vertex : fenêtre de raccord dans le donneur et (D = 0 ou n_d − s₁ ≥ 11) ; autres
segments : D = 0 ou s₀ − D ≥ V. À défaut (repli « corps », flag 2), un segment intermédiaire peut être pris dans le
corps d'un donneur plus court.

**[7] Cellule de covariance.** Cellule (tranche, n_c) d'effectif ≥ `raccord_min`, n_c = n de préférence, sinon la plus
proche plus longue (jusqu'à n + 20), sinon la plus proche plus courte (repli « cellule », flag 1).

**[8] Décalages et raccord.** Segment de fin aligné sur la fin du donneur, segment du vertex aligné sur le vertex,
segments intermédiaires alignés sur la fin si possible, sinon décalage tiré pour rester dans le corps du donneur. Le
résidu normalisé est assemblé depuis la fin : le premier segment est copié ; chaque segment suivant est le segment du
donneur corrigé par la régression linéaire sur les écarts déjà connus (fenêtre de W_r nœuds au-delà du segment et
nœuds suivants du donneur) : e_S = e_d,S + C_SP·(C_PP + λ·diag)⁻¹·(e_P − e_d,P), C étant la covariance de la cellule
(sous-matrice alignée sur la fin, ou sur le vertex pour le segment du vertex), λ = `raccord_reg` × moyenne de la
diagonale (×10 et nouvel essai si C_PP n'est pas définie positive).

**[9] Profil.** z_m = e_m (corps) ; nœuds du vertex : z_m = h_m + g_m·e_m (tranche du noyau) ; q_m = μ_m + mb_{b_m} +
sb_{b_m}·z_m ; valeurs négatives mises à 0.

**[10] Dernier nœud.** Pour les `fin_rapport` derniers nœuds : q_m = exp(lr_k)·q_{m−1}, lr_k étant le rapport du
donneur du segment de fin (si au moins un des voisins de [6] a ce rapport défini).

**[11] Troncature et charge.** Comme la reconstruction : coupure au premier nœud ≤ 0 après le maximum. Refus s'il
reste moins de 2 nœuds. Puis q est multiplié pour que 0,5·δ·q₀ + δ·Σ_{m≥1} q_m = Q.

**[12] Sortie.** Profil q (e⁻/cm, n nœuds), statut de rallonge, flags : 1 repli cellule, 2 repli corps, 4 vertex
prolongé (KE/A au-delà de la zone mesurée du Z), 8 Z extrapolé. Codes de refus 1 à 15 : `tables_profil.REFUS`
(1–5 : hors domaine, définitifs ; 6–15 : un nouveau tirage peut réussir).

### 5.1 Utilisation

```
python3 py/gef_entrees.py gef_entrees.cfg      # noyaux depuis un fichier GEF (les deux fragments de chaque événement)
python3 py/gen_profil.py gen.cfg
```

`gen.cfg` : `tables_dir`, `entrees` (une ligne par noyau : `Z A KE ux uy uz`), `sortie_dir`, `seed`, `essais`,
`n_reference`, `n_max`. Sorties : `profils.txt` (`id Z A incl Q n rallonge q…`), `flags.txt` (`id code flags essais`),
`bilan.txt`, `cas_reference.jsonl`. Environ 640 profils/s.

Depuis Python :

```python
from tables_profil import Tables, Entree
import numpy as np
T = Tables("tables/generation")
q, flags, choix, essais = T.generer(Entree(46, 116, 105.0, [0.3, 0.9, 0.2]), np.random.default_rng(1))
```

**Ce que le générateur ne fait pas** : il ne vérifie pas que la trace est contenue dans le plan de pads (il ne connaît
pas la position du vertex) : la chaîne de simulation doit rejeter ces fragments comme le fait l'analyse, à partir de
la longueur générée (n nœuds). Il génère chaque fragment indépendamment.

---

## 6. Validation

### 6.1 Réserve

10 % des événements (indice % 10 == 9) n'ont servi à aucune table. `build_tables ... etape=tables reserve=2` écrit
leurs entrées et leur profil réel (`tables/reserve/reserve.txt`) ; `py/valide_reserve.py valide.cfg` les génère avec
les mêmes (Z, A, KE, u) et compare profils générés et réels par le test adversarial (`py/etude_adverse.py` : un
classifieur apprend à distinguer réel et généré ; AUC = 0,5 : indiscernables), une passe par graine.

Résultats (19 715 fragments, 3 graines) : **AUC 0,503 ; 0,499 ; 0,505** (contrôle réel/réel :
0,506 ; 0,485 ; 0,499). Groupe « vertex prolongé » (5,7 % des fragments) : 0,499 ; 0,487 ; 0,526. n réel
34,38 ± 4,07, généré 34,38 ± 4,07. Les écarts d'environ 0,01 entre graines sont le bruit du découpage
apprentissage/test ; comparer des AUC sur plusieurs graines.

### 6.2 Une autre implémentation (cas de référence)

Avec des générateurs aléatoires différents, deux implémentations ne produisent pas les mêmes profils. Mais
`cas_reference.jsonl` (écrit par `gen_profil.py`, `n_reference > 0`) donne pour chaque cas l'entrée, **les choix du
tirage** et le profil attendu. Une autre implémentation de l'assemblage doit redonner le profil nœud par nœud :

```
python3 py/test_reference.py tables/generation tables/gen_gef/cas_reference.jsonl
```

(sur le même principe pour un autre code). Le tirage d'une autre implémentation se valide statistiquement :
distributions de n et de la fin, test adversarial sur la réserve.

### 6.3 Population GEF

`py/etude_gef.py` passe un fichier GEF au crible du domaine sans générer (10 millions d'événements, directions
isotropes). Dans l'acceptance angulaire, 99,9998 % des événements ont leurs deux fragments dans le domaine (15 refus
sur 8,1 millions : Z 28–29 et 69–70). 10 % des événements utilisent un chemin extrapolé pour au moins un fragment,
presque toujours le vertex prolongé d'un Z mesuré ; les Z extrapolés concernent 0,1 % des fragments.

### 6.4 Visualisation interactive

```
python3 py/visu_generateur.py visu.cfg
```

(`visu.cfg` : `tables_dir = tables/generation`, `reserve = tables/reserve/reserve.txt`, `seed`.) Une fenêtre où l'on
saisit Z, A, KE (MeV) et l'inclinaison ; chaque clic sur « Générer » produit un nouveau profil, tracé avec le profil
moyen des tables et jusqu'à 5 profils réels voisins pris dans la réserve. Abscisse au choix : x = r/A (cm/u) dans le
repère de l'ancrage total (par défaut : chaque profil, généré ou réel, est ancré avec le profil moyen des tables de
son Z et sa charge, et des profils de A différents se superposent), ou distance en mm au vertex ou à la fin de trace. Choix des voisins : même Z et même tranche d'inclinaison ; KE/A à moins de 0,03 MeV/u de celui demandé
(fenêtre doublée, jusqu'à 0,24 MeV/u, s'il en manque) ; tri par écart en A, puis en KE/A. Si le A demandé n'existe
pas dans la réserve pour ce Z, l'encadré donne le A le plus proche. L'encadré donne n, le statut de rallonge,
les flags ou le motif d'un refus. Pour les Z rares (30–33, 65–68), la réserve contient peu de profils, parfois aucun.

---

## 7. Limites connues

* **Z extrapolés (30–33, 65–68)** : test en cachant les Z de bord (test B) : AUC 0,59 au bord bas et 0,56 au bord
  haut (cachés à une distance de 1 à 4 Z des Z gardés). Sur les vrais Z 31–33 et 65–67 (224 fragments), AUC 0,52
  [0,42–0,61] : pas de défaut grossier, statistique faible. Pour Z ≤ 33, le profil côté vertex repose sur le modèle
  des tables de perte d'énergie.
* **Replis** (cellule plus courte, segment dans le corps) : 0,2 % des profils, trop peu pour une AUC séparée.
* **Domaine** : Z 30–68, inclinaison ≤ 75° (au-delà, pas de cellule de covariance), θ ≤ 80°, KE/A ≥ 0,2 MeV/u.
  Côté grand KE/A, un Z mesuré est limité par l'étendue de ses fragments dans les données (§3.2, étape 4) : 1 refus
  sur 19 715 fragments de la réserve, 1 sur 200 000 noyaux GEF. Lever cette limite demanderait d'étendre les grilles
  du profil moyen dans `prolonger_mu`, avec une normalisation du corps pour les cases nouvelles.
* **Source unique** : les tables décrivent la simulation `reco_pad5mm_200k` (géométrie, gaz, électronique,
  reconstruction de cette production). Toute modification de la chaîne de simulation ou de reconstruction demande de
  reconstruire les tables, puis de refaire §6.
* **Un fragment étiqueté par événement** (`one_fragment = 1`), comme dans les données réelles (l'autre fragment a un Z
  connu mais une masse inconnue).
* Les deux fragments d'un événement sont générés indépendamment.

---

## 8. Historique

La méthode a été figée le 10/12/2026 après une étude complète, conservée dans `../table_etude` (tag git
`fin_etude_2026_12` ; sorties dans `../table_etude/sorties/`, non suivies). Principaux choix écartés :

* pondérations de donneurs entiers (`copie`, `signe`, `absnorm`, `exp2`) : remplacées par la recombinaison de segments
  (`seg`) ;
* corrélation fin/vertex (`corr_dend`), centrage par n (`centrage_n`), tailles de donneurs décalées : sans gain ;
* lois en Z pondérées ou lissées (`L1lnw`, `L1lnl`) : sans gain sur L1ln ;
* tables de perte d'énergie pour passer d'un Z à l'autre : moins bonnes que L1ln ; gardées seulement pour la forme en
  énergie ;
* prolongement côté vertex en loi de puissance : remplacé par la méthode hybride (test B, bord bas 0,63 → 0,59) ;
* inclinaison jusqu'à 90° : pas de cellule de covariance au-delà de 75°.
