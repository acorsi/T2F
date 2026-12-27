# reco_profil : reconstruction des profils dE/dx des fragments de fission

Entrée : fichier h5 produit par le simulateur `drift` (`analysis/drift`).
Sortie : pour chaque évènement, vertex, directions des deux fragments, profil dE/dx le long de chaque fragment
(valeurs aux nœuds et incertitudes), fin de la charge R de chaque fragment et son incertitude (fin en marche, défaut),
drapeau « fin non contenue » ; si le h5 d'entrée vient d'une simulation, Z, A et KE vrais de chaque fragment (labels).

**Règle absolue : aucune identité lourd/léger (H/L) dans la reconstruction.** Convention : fragment 0 = demi-plan
y > y_plane, fragment 1 = demi-plan y < y_plane.

Les labels de simulation (Z, A, KE) sont ajoutés à la sortie **après** la reconstruction de chaque évènement, sans
jamais l'influencer (section « Labels de simulation »).

## Contenu

| Dossier | Rôle |
|---|---|
| `reco/` | Python, **à plat** (les scripts s'importent par leur nom, ne pas les répartir en sous-dossiers) |
| `src/` | serveurs C++ (base de fonctions « chapeau ») ; la physique vient de `drift`. `profile_basis_end.cpp` (défaut) : formats de requête classique, `#fast 1`, `#fast 2` et `#fast 3` (fin en marche) ; `profile_basis_fast.cpp` : version précédente (classique et `#fast 1` seulement) |
| `slurm/` | `submit_prod.sh`, `task_prod.sh` : production sur le cluster |
| `tests/` | non-régression et comparaisons |
| `docs/` | notes de référence (chaîne de traitement, exploitation cluster) |
| `CMakeLists.txt` | compile `profile_basis_end` et `profile_basis_fast` avec les sources de `drift` (option `DRIFT_DIR`) |

### Dans `reco/`

Cœur de la chaîne : `t2f_io`, `reco_dir`, `reco_split`, `rings`, `view_fit` (réponse électronique et modèle de bruit),
`view_pads`, `fit_profile`, `refine_geom`, `whiten_fast`, `jac_fast`, `end_fit` (fin en marche), `prod_refine`
(production), `prod_io`, `missing_slices` (tranches à calculer), `merge_prod`, `cfg_from_h5`.
Outils : `view_list`, `viz_summary`, `view_profile` (visualisation), `compare_prod` (comparaison de deux productions,
avec la vérité), `diag_band`, `diag_couronnes` (diagnostics), `end_stats` (statistique de la fin et de la forme du profil,
version d'origine contre fin en marche, avec la vérité), `test_end` (contrôles du serveur `profile_basis_end`),
`refine_fast`, `run_par`, `profile_refine` (analyse avec vérité, exécution locale parallèle, profilage).

`view_pads.py` existe aussi dans `analysis/drift/analysis` (visualisation de la sortie de `drift`) : les deux copies sont
identiques au moment de la séparation.

## Dépendance à drift

Le serveur calcule la réponse à chaque chapeau avec la même chaîne que `./process`. Il compile donc des fichiers de
`drift` (`pad_geometry`, `weighting_potential`, `psi_builder`, `psi_table`, `noise` et leurs en-têtes) : aucune copie.
`PadPlane::project_hats` (balayage rapide de tous les chapeaux) fait partie de `drift/src/pad_geometry.cpp`.
Le cfg de la simulation n'est pas copié non plus : `reco/cfg_from_h5.py` le reconstruit depuis le h5 traité
(attribut `config_text` de `/metadata`), ce qui garantit que serveur et données ont la même configuration (modèle
d'inter-pad `inter_pad_model` compris). `table_R` y est fixé à la valeur déjà choisie par `drift`.

Le contrat entre les deux projets est le h5 de `drift`. La reconstruction ne lit que `/metadata`, `/pads`, `/event_id`
et `/P/{pid, pk0, pnt, pqn, phase}` (voir `docs/T2F_chaine_reco_reference.md`). Pour les labels (après la
reconstruction), `prod_refine.py` lit en plus `/vertex` et, s'ils existent, `/H` et `/L` (`theta`, `phi`, `Z`, `A`, `KE`).

## Compilation

    cd reco_profil
    cmake -S . -B build && cmake --build build -j8

Cela compile `build/profile_basis_end` (à utiliser) et `build/profile_basis_fast` (version précédente).
Après une mise à jour de `CMakeLists.txt` extraite d'une archive, relancer `cmake -S . -B build` : l'archive peut
restaurer une date plus ancienne que celle des fichiers générés (extraire avec `tar -xzmf` évite le problème).

Si `drift` n'est pas à `../drift` : `cmake -S . -B build -DDRIFT_DIR=/chemin/vers/analysis/drift`.
Sur Mac, il faut un environnement Conda contenant libomp (ou `brew install libomp`).

## Utilisation locale

    python3 reco/cfg_from_h5.py sortie_drift.h5 drift_from_h5.cfg
    python3 reco/prod_refine.py sortie_drift.h5 --exe build/profile_basis_end --cfg drift_from_h5.cfg \
        --exe_args n_threads=1 --delta 0.192 --lam 1e-5 --chunk 10 --tmpdir /tmp/mon_run --out mon_run

`--delta` (pas des chapeaux, cm) : 0.2 par défaut ; la configuration validée utilise 0.192 = 4 × `step_size_eff`
(0.048 cm pour les fichiers actuels). La fin en marche et le bord au vertex sont actifs par défaut et demandent
`--exe .../profile_basis_end` (sinon arrêt avec un message) ; version d'origine : `--end_fit 0 --vtx_bc 0`.

Sorties : `mon_run_prod.h5` (format : `reco/prod_io.py`) et `mon_run_skipped.csv` (évènements écartés et raison).

Profils tronqués en fin (depuis `prod_refine 3`) : le profil sauvé s'arrête au dernier nœud positif (coupe au premier
nœud <= 0 après le maximum). Les nœuds coupés n'ont pas de charge (zéros exacts de l'ajustement c >= 0) ; `n_nodes` = nœuds
sauvés, `n_grid` = nœuds de la grille ajustée, `n_cut`, `n_pos_cut`, `end_pos10`, `end_pos25` : voir `reco/prod_io.py`.
Avec la fin en marche, la troncature ne coupe presque plus rien (le profil s'arrête en R par construction).
Contrôle : `python3 tests/check_troncature.py mon_run_prod.h5`.
Options : `python3 reco/prod_refine.py --help`.

## Fin de profil en marche et bord au vertex (version `prod_refine 4`, défaut)

Motivation : avec la version d'origine (rallonge de grille et lissage relâché en fin de trace), la chute finale du
profil était arrondie, avec parfois une bosse ou une remontée non physique juste avant, et une pente parfois positive au
vertex. Le fragment s'arrête en réalité en un point : la chute est une marche placée à une position continue, vue à
travers la grille de pas `delta`.

Modèle (`reco/end_fit.py`, phase qui remplace la rallonge, géométrie fixée) :

- pour chaque fragment, le profil vaut l'interpolation linéaire des chapeaux pour l < R et 0 au-delà ; R (cm, le long de
  la trace 3D depuis le vertex) est ajusté. Le serveur coupe la charge en R à la source (voxels au-delà retirés, voxel
  coupé gardé au prorata) : la fin passe par toute la chaîne (diffusion, induction, préampli, CAN) et la réponse varie
  continûment avec R ;
- la pénalité de courbure ne traverse jamais la marche (lissage uniforme : `--lam_end_fac` n'est pas utilisé) ;
- profil décroissant imposé sur le dernier centimètre avant R (`--end_mono 1.0`) : interdit la remontée juste avant la
  chute (reparamétrisation c = T z, z >= 0, même solveur NNLS) ;
- départ de R, sur un profil sans coupure : coupe au premier nœud nul après le maximum, puis dernière descente sous 10 %
  du maximum (le chi2 est presque plat quand R est trop long : le départ doit être bon) ; balayage de R de -0.5 à
  +0.5 cm (`--end_scan_step`, 0.25 cm), puis Levenberg-Marquardt sur (R_0, R_1) ; σ_R tiré de (J^T J)^-1 (le profil est
  réajusté à chaque évaluation) ;
- bord réfléchi au vertex (`--vtx_bc 1`) : nœud fantôme c[-1] = c[1], soit une ligne 2 (c[1] - c[0]) de même poids que
  les autres lignes de courbure (pente nulle en l = 0) ; s'applique au profil final, pas à l'ajustement de la géométrie.

Options (communes, `refine_geom.add_common_args`) et valeurs par défaut :

| Option | Défaut | Rôle |
|---|---|---|
| `--end_fit` | 1 | fin en marche (0 : rallonge d'origine) ; `refine_geom.py` garde 0 (non géré) |
| `--vtx_bc` | 1 | bord réfléchi au vertex (0 : bord libre d'origine) ; `refine_geom.py` garde 0 |
| `--end_mono` | 1.0 | longueur (cm) de la zone décroissante avant R (0 : sans) |
| `--end_lam_fac` | 1 | facteur de la pénalité de courbure dans cette zone (0.3 testé : moins bon) |
| `--end_scan` / `--end_scan_step` | 1 / 0.25 | balayage de R et son pas (cm) |
| `--end_fd`, `--end_iter`, `--end_maxstep` | 0.01, 8, 0.1 | différences finies, itérations et pas maximal (cm) de l'ajustement de R |
| `--end_tail` | 1 | seuls les chapeaux de fin sont recalculés pendant l'ajustement de R (format `#fast 3`, résultat identique bit à bit) |
| `--end_gram` | 1 | G0 = Aw Aw^T assemblé par blocs (bloc des chapeaux de tête calculé une fois ; identique aux arrondis près) |

Sortie (`reco/prod_io.py`) : champs `R`, `R_sig` (n, 2) et `n_iter_R` (n) ; NaN / 0 en version d'origine. `end_bad` (n) = 1
si la fin en marche dégrade le chi2 (`chi2_prof - chi2_geom > 0.05`) : R probablement faux. `end_pos10`,
`end_pos25` sont mesurés sur le profil coupé en R. Le dernier nœud sauvé peut être au-delà de R : il fixe seulement la pente
entre le nœud précédent et R. `dL = max(0, R - L_base)` ; `not_contained` = R a atteint sa borne haute (L_base +
`ext_max`) ; `tail_ratio`, `tail_sigma` = NaN. Les options sont enregistrées dans les attributs (`version` = `prod_refine 5`,
`end_fit`, `vtx_bc`, `end_mono`, `end_scan`, `end_scan_step`, `end_lam_fac`, `end_gram`).
`merge_prod.py` refuse de fusionner des versions ou des réglages différents.

Validation (simulation, 300 évènements, 598 fragments, même géométrie pour toutes les versions, `reco/end_stats.py`) :

- forme (énergie par pas ajustée contre vraie, écart quadratique / maximum, médiane) : dernier centimètre 0.0356 → 0.0286
  (72 % des fragments améliorés), vertex 0.0257 → 0.0249 (bord au vertex : 65 % améliorés), milieu inchangé ; chi2 inchangé ;
- position de la fin contre L_vrai (dernier voxel avec dE > 0), dispersion autour du décalage : `end_pos10` d'origine
  0.48 mm (68 %), 0.87 mm (95 %), max 1.4 mm, décalage +0.25 mm ; fin en marche 0.46 mm, 1.09 mm, max 1.7 mm, décalage
  -0.2 mm. R seul a une queue plus longue (max 2.5 mm) : un σ_R grand signale une fin en rampe où R est mal défini ;
  `end_pos10` est la mesure de fin à utiliser.

Comparer les profils : affichage par pas (charge moyenne sur chaque pas = intégrale du profil / delta), qui compare la
même grandeur pour l'ajustement et la vérité. Aux nœuds, un profil coupé en R n'est pas comparable près de la fin à la
vérité moyennée sur le chapeau (le chapeau du dernier nœud déborde au-delà de la fin) : il y paraît trop haut.

Formats de requête du serveur `profile_basis_end` (voir l'en-tête de `src/profile_basis_end.cpp`) : `#fast 2` = `#fast 1`
+ R sur chaque ligne de direction (`ux uy uz L R`, R <= 0 : pas de coupure) ; `#fast 3` = `#fast 2` + premier chapeau
calculé m0 (`ux uy uz L R m0`). drift n'est pas modifié : le voxel coupé passe par un second appel à `project_hats`.

## Labels de simulation (Z, A, KE)

Si le h5 d'entrée contient `/H` et `/L` (simulation), `prod_refine.py` ajoute à la sortie, **après la reconstruction de
chaque évènement et sans jamais l'influencer**, quatre colonnes de forme (n, 2) (colonne 0 = fragment 0, colonne 1 =
fragment 1) :

| Colonne | Contenu |
|---|---|
| `frag_Z`, `frag_A` | Z et A vrais du fragment |
| `frag_KE_true` | énergie cinétique vraie (unité de `/H/KE`, `/L/KE`) |
| `label_cos` | cosinus entre la direction reconstruite et la direction vraie du fragment attribué (contrôle) |

Attribution (fonction `truth_labels` de `prod_refine.py`) : pour H et pour L, la trajectoire vraie projetée dans (x, y)
est suivie par pas de 2 mm depuis le vertex ; on retient les pads de l'évènement (`/P/pid`) à moins d'un pitch. On choisit
l'affectation conjointe (H→0, L→1) ou (H→1, L→0) qui maximise le nombre de pads communs avec les pads de l'évènement de
chaque demi-plan. Le nombre d'affectations à égalité est affiché en fin de production (il doit rester 0).

Sans `/H` ni `/L` (données réelles) : Z = -1, A = -1, KE = NaN, cosinus = NaN.

Contrôle : `tests/check_labels.py` vérifie que les colonnes de la reconstruction sont identiques à une production de
référence, recalcule l'attribution indépendamment (signe de la composante de la direction selon y, valable quand le
vertex est dans le plan y = y_plane) et la confronte à `/P/pflag` (1 = H seul, 2 = L seul, 3 = H et L, 0 = fantôme) :
les pads « H seul » doivent être dans le demi-plan attribué à H, les pads « L seul » dans celui de L.

## Utilisation sur le cluster (Slurm)

    bash slurm/submit_prod.sh FICHIER.h5 DOSSIER_SORTIE [SLICE=300] [MAXPAR=100]
    python3 reco/merge_prod.py DOSSIER_SORTIE [--out fichier.h5] [--partial]

`submit_prod.sh` lit le nombre d'évènements dans le h5, reconstruit le cfg et ne soumet que les tranches manquantes.
Variables d'environnement : `PRARGS` (options supplémentaires de `prod_refine.py`), `NEV` (seulement les NEV premiers
évènements). Plusieurs fichiers de `drift` (`_000.h5`, `_001.h5`...) : un appel par fichier, dans le même dossier de sortie.
Chaque appel est un job array séparé, avec sa propre limite `MAXPAR`.

Les tranches s'appellent `slices/s_<premier évènement>_prod.h5` (numéro global, comme `/event_id`). Chacune contient
l'intervalle traité (`first_event`, `last_event`, évènements écartés compris). `merge_prod.py` s'en sert pour vérifier
qu'il n'y a ni trou, ni recouvrement, ni fin manquante, et que les réglages et la configuration de `drift` sont les mêmes
partout. `--partial` accepte un résultat incomplet. Si les tranches viennent de plusieurs fichiers de `drift`,
`event_index` vaut `event_id` dans le fichier fusionné.

Une tranche de 300 évènements prenait environ 6.5 min sur un nœud peu chargé et jusqu'à 30 min sur des nœuds pleins
(avant les réglages de `prod_refine 5`). Les limites courtes sont servies plus vite : ajuster `SLICE` pour des tâches de
5 à 10 min. `MaxArraySize` vaut 1001 : au plus 1001 tranches par soumission. `SLICE` ne peut pas changer dans un dossier
qui contient déjà des tranches du même fichier (arrêt avec un message).
Numpy doit tourner sur un seul thread (variables `OMP_NUM_THREADS=1` etc. de `task_prod.sh`) ; à la main sur un nœud,
les exporter aussi.
Détails d'exploitation, environnement et performances : `docs/T2F_fast_basis_resume.md`
(les chemins `fast_basis/py` de ce document correspondent à `reco/` ici).

## Tests

    python3 reco/test_end.py sortie_drift.h5 --exe build/profile_basis_end --cfg drift_from_h5.cfg --event 8
                     # serveur fin en marche : #fast 2 sans coupure == #fast 1, continuité en R, #fast 3 == #fast 2 (bit à bit)
    python3 reco/end_stats.py sortie_drift.h5 --exe build/profile_basis_end --cfg drift_from_h5.cfg --delta 0.192 --n 300
                     # fin et forme : version d'origine, fin en marche, fin en marche + vertex (même géométrie, vérité)
    python3 reco/compare_prod.py A_prod.h5 B_prod.h5 [--tri e10] [--h5 sortie_drift.h5]
                     # viewer : deux productions et la vérité, évènement par évènement (touche u : par pas / aux nœuds)
    bash tests/run_tests.sh /chemin/vers/profile_basis /chemin/vers/drift.cfg
    python3 tests/test_jac_fast.py 6
    python3 tests/cmp_h5.py ref_prod.h5 nouveau_prod.h5      # deux sorties de production : discrets identiques, continus <= 1e-4
    python3 tests/check_labels.py ref_prod.h5 nouveau_prod.h5 sortie_drift.h5   # labels (voir « Labels de simulation »)
    python3 tests/check_troncature.py nouveau_prod.h5                                # troncature de fin

`profile_basis` est l'exécutable de `drift` compilé avec `-DT2F_PROF=ON`.
