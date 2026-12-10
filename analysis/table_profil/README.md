# table_profil

Tables de profils dE/dx des fragments de fission, construites à partir des profils reconstruits par
`reco_profil`, pour qu'une simulation puisse générer, pour un triplet (Z, A, KE), un profil qui ressemble à un
profil reconstruit : même forme moyenne, même longueur, même bruit, même énergie.

La vérité de simulation (Z, A) ne sert qu'à **construire** et **valider** les tables. La reconstruction elle-même
n'utilise aucune information sur l'identité des fragments, et `label_cos` n'est jamais lu.

---

## 1. Organisation du dossier

```
table_profil/
├── CMakeLists.txt         compilation (dépend de analysis/drift pour la lecture HDF5 et le .cfg)
├── table_profil.cfg       configuration du programme C++ (clé = valeur)
├── inc/, src/             code C++
├── build/                 compilation et exécutable ./table_profil
├── py/                    scripts Python (figures, générateur de référence) et leurs .cfg
├── tables/                tables mesurées (tâche build_table)
└── tables_complet/        tables complétées, une par Z de Z_table_min à Z_table_max (tâche complete_tables)
```

| Fichier | Rôle |
|---|---|
| `src/main.cpp` | lecture du `.cfg`, ouverture du fichier de reco, lancement des tâches |
| `src/reco_file.cpp` | lecture du fichier HDF5 de `reco_profil` (`RecoFile`) |
| `src/profiles.cpp` | sélection des fragments, choix d'un fragment par événement, ancrage, abscisse x = r/A |
| `src/noise_check.cpp` | analyse des fluctuations (décalage, échelle, bruit local corrélé) ; tâche `noise_check` |
| `src/table_local.cpp` | modèle de génération, calibration par bouclage, écriture des tables (formats 3 et 4) |
| `src/commun.cpp` | partie commune du modèle (format 4) : tâche `build_commun`, lecture de `commun.dat`, angles, motifs de fin |
| `src/build_table.cpp` | tâche `build_table` : une table par Z |
| `src/complete_tables.cpp` | tâche `complete_tables` : diagnostic des Z douteux, synthèse des Z manquants ou douteux |
| `src/energy_check.cpp` | tâche `energy_check` : bilan d'énergie des profils |
| `src/stats.cpp` | statistiques (médiane, sigma robuste…) |
| `py/gen_from_table.py` | **générateur de référence** : génère des profils depuis les tables, écrit un h5 au format de reco_profil |
| `py/view_table.py` | figures des tables |
| `py/view_noise.py` | figures du diagnostic `noise_check` |
| `py/adv_test.py` | test par classifieur : un modèle peut-il distinguer profils reconstruits et générés ? (section 7) |
| `py/fluct_diag.py` | décomposition de la variance du bruit et structure du résidu, par Z (section 8) |
| `py/angle_diag.py` | dépendance des fluctuations en angle et en position du vertex, tous Z ensemble (section 8) |
| `py/bank_test.py` | prototype abandonné (banque d'exemplaires) ; ses fonctions servent à fluct_diag et angle_diag |

Dépendances : HDF5 (C), un compilateur C++17 (imposé par `h5reader.hpp` de drift), les sources de drift
(`../drift/src/h5reader.cpp`, `../drift/inc/config_file.hpp`, `../drift/inc/h5reader.hpp`). Python 3 avec numpy,
h5py, matplotlib pour les scripts.

---

## 2. Conventions et unités

| Grandeur | Unité | Définition |
|---|---|---|
| δ (`delta`) | cm | pas des nœuds de la reco (attribut du fichier h5, 0,2 cm dans les runs actuels) |
| nœud m | — | m = 0 au vertex ; le nœud m est à s = m δ du vertex, le long de la trace |
| q, q_moy, σ_loc | e⁻/cm | charge par unité de longueur |
| r | cm | distance à la fin du profil : r = n_nodes δ − s |
| x | cm/u | x = r / A, puis décalé pour que x = 0 au point d'ancrage ; x > 0 vers le vertex, x < 0 vers la fin de trace |
| W | eV | énergie moyenne par paire (26 eV) |
| KE | MeV | énergie **apparente** : KE = W × intégrale du profil ; sans PHD |
| KE/A | MeV/u | énergie apparente par nucléon |
| δ_mm (décalage) | mm | décalage de la chute d'un profil par rapport au profil moyen |

**Profil reconstruit** : linéaire entre les nœuds, demi-chapeau au vertex, dernier chapeau entier ; le profil
s'annule en s = n_nodes δ. Son intégrale (en e⁻) est

    Q = δ ( q_0 / 2 + q_1 + q_2 + … + q_(n-1) )

et l'énergie apparente vaut KE = W Q × 10⁻⁶ MeV.

**Ancrage** : chaque profil est repéré par le point où l'intégrale de q dx, depuis la fin du profil, vaut
Q_ref = eps_ref × 10⁶ / W (e⁻/u), soit une énergie résiduelle de eps_ref MeV/u (0,2 MeV/u). On place x = 0 en ce
point. Comme x = r/A, l'intégrale de q dx est une énergie par nucléon : tous les profils d'un même Z se
superposent, quelle que soit leur énergie, et l'ancrage ne dépend que de la fin de la trace. Le calcul est exact
(q linéaire entre deux points, donc intégrale du second degré).

---

## 3. Ce que fait le code

### 3.1 Sélection des profils (`profiles.cpp`)

Pour les `n_events` premiers événements du fichier (0 = tous) :

1. **un fragment par événement** (`one_fragment = 1`) : lourd ou léger tiré au hasard avec la probabilité 1/2
   (lourd = plus grand A vrai ; si les deux A sont égaux, fragment 0 ou 1 au hasard). Le choix est fait **avant**
   les coupures : si le fragment tiré est écarté, l'événement ne fournit rien (un repli sur l'autre fragment
   biaiserait la sélection). Le tirage suit l'ordre du fichier, avec la graine `seed` : il est le même pour toutes
   les tâches et ne dépend pas de `n_events`. Avec `one_fragment = 0`, les deux fragments sont pris ;
2. fragment étiqueté (Z, A connus), Z dans [Z_min, Z_max] ;
3. contenu (`not_contained = 0`) si `require_contained = 1` ;
4. trace n'atteignant pas la grille si `dkg > 0` ;
5. au moins 2 nœuds après retrait de `n_skip` nœuds côté vertex ;
6. intégrale totale ≥ Q_ref (sinon on ne peut pas ancrer).

Chaque profil retenu est rangé depuis la fin (x croissant), ancré (x = 0 à l'ancrage), avec son A et son KE/A
apparent.

**Garde-fou contre les profils aberrants** (échecs de la reconstruction), dans `build_table` et `noise_check`, avant
toute autre analyse : l'analyse de 3.2 est faite une première fois sur tous les profils du Z ; pour chaque profil on
calcule le χ² réduit du résidu dans le corps de la trace (moyenne de (résidu / σ_res)²), le décalage δ (mm) et
l'échelle g. Un profil est écarté si log χ² > médiane + `k_aberrant` × écart robuste de log χ² (le χ² est une moyenne
sur peu de degrés de liberté effectifs, très dissymétrique : le seuil est pris sur son logarithme), si δ ou g
s'écarte de la médiane de plus de `k_aberrant` écarts robustes (écart robuste = 1,4826 × médiane des écarts absolus),
ou si son décalage n'a pas pu être ajusté. La position de la fin du profil n'est pas un critère : une rallonge longue
est un comportement de la reco, qui doit rester dans la population ; les fins hors norme sont seulement comptées. La
liste des profils écartés (événement, fragment, A, KE/A, χ², δ, g, fin, raison) est écrite dans
`<output_dir>/aberrants/aberrants_Z<Z>.txt` (build_table) ou `<noise_dir>/aberrants_Z<Z>.txt` (noise_check) ; un
avertissement est affiché si plus de 1 % des profils d'un Z sont écartés (signe que le seuil touche les queues
normales). Sur un synthétique avec 1 % de profils abîmés (pic × 6, profil retourné, moitié côté vertex × 0,4), 31
sur 33 sont trouvés, et aucun profil sain n'est écarté.

Les scripts Python (`gen_from_table.py`, `adv_test.py`, `fluct_diag.py`) lisent les mêmes listes (clé
`aberrants_dir`) pour retirer les mêmes profils. Comme `build_table` ne voit qu'un fragment par événement, les listes
pour tous les fragments se produisent avec `noise_check` et `one_fragment = 0` (voir 4.3).

### 3.2 Analyse des fluctuations (`noise_check.cpp`)

Pour un Z, sur la grille de pas dx = δ / A_moy :

1. **profil moyen** q_moy(x) des profils ancrés ;
2. **décalage δ** de chaque profil : moindres carrés entre le profil et le gabarit sur la chute (zone où le gabarit
   est entre 10 et 90 % de son maximum côté fin, élargie), balayage de ±2 pads (grossier puis fin), raffinement
   parabolique, deux passes (contre q_moy puis contre le gabarit réaligné). Les profils dont le minimum tombe au bord
   du balayage sont exclus ;
3. **profil moyen réaligné** m_al(x) (profils décalés de −δ) ; ses points peuplés (n ≥ max(20, 0,1 N)) définissent le
   corps de la trace (m_al ≥ `noise_bulk_frac` × max) ;
4. **échelle g** de chaque profil : moindres carrés g m_al contre le profil réaligné, sur le corps de la trace ;
5. **résidu aux nœuds** : q_nœud − g m_al(x_nœud − δ) ; son écart-type par point de grille σ_res(x), par niveau de m_al,
   et sa **corrélation entre nœuds** distants de 1 à `noise_max_lag` nœuds (corps de la trace) ;
6. longueur : nœuds par profil et zéros en fin de profil.

La tâche `noise_check` écrit ces résultats pour les Z demandés ; `build_table` utilise la même analyse.

### 3.3 Modèle de génération (format 3 ; le format 4 ajoute la partie commune, section 3.7)

Un profil d'un fragment (Z, A, KE) est généré ainsi (détail complet en section 6) :

    q_m = g · q_moy(x_m − δ_mm/(10 A)) + σ_loc(x_m) · b_m

- δ_mm, g : un tirage gaussien corrélé par profil (`delta_sigma_mm`, `g_moyenne`, `g_sigma`, `corr_delta_g`) ;
- b : bruit local corrélé entre nœuds, obtenu en filtrant un bruit blanc N(0,1) par un filtre symétrique h
  (2K+1 coefficients, Σh² = 1) dont l'autocorrélation reproduit la corrélation mesurée ;
- les nœuds vont du vertex (énergie KE) jusqu'à la fin de trace `x_fin` ;
- valeurs négatives mises à 0, puis profil remis à l'échelle pour que son intégrale vaille exactement KE / W
  (comme pour un profil reconstruit, dont l'intégrale est l'énergie).

### 3.4 Calibration par bouclage (`table_local.cpp`, tâche `build_table`)

Les grandeurs mesurées sur les profils reconstruits (q_moy, σ_res, ρ, dispersion de δ et de g, longueur) sont
**biaisées par l'analyse elle-même** (l'ajustement de δ et g absorbe une partie du bruit, etc.). On ne peut donc pas
les mettre telles quelles dans le générateur. `build_table` cherche les paramètres **d'entrée** du générateur tels
que les profils générés, **mesurés avec la même analyse**, redonnent les mesures de la reco :

1. on génère la même population (mêmes A et KE que les profils reconstruits du Z), avec les mêmes nombres aléatoires
   pour un profil donné à chaque itération ;
2. on la mesure avec l'analyse de 3.2 ;
3. on corrige :
   - q_moy : q_entrée += q_reco − q_généré, point par point ;
   - σ_loc : σ_entrée × σ_reco / σ_généré (rapport borné à [0,5 ; 2]) ;
   - ρ : ρ_entrée += ρ_reco − ρ_généré ;
   - δ et g : **linéaire en variance** : variance mesurée = gain × variance d'entrée + plancher.
     Itération 0 : entrée nulle → plancher ; itération 1 : entrée = mesure reco → gain ; ensuite
     variance d'entrée += (reco − généré) / gain, bornée à 0 ; la covariance δ-g de même ;
   - x_fin : décalé de (nœuds_reco − nœuds_générés) × δ / A_moy (format 3 ; format 4 : voir 3.7) ;
4. après `calib_iter` corrections, on garde l'itération qui ferme le mieux (critère combinant δ, g, ρ, q_moy, σ_loc,
   longueur ; format 4 : plus la fin et le vertex, avec un poids 0,3, et seulement à partir de l'itération 3).

La fermeture de σ_loc n'est calculée, et σ_loc n'est corrigé, qu'aux points de grille où le résidu a au moins
`n_min_pt` nœuds dans la reco et dans le généré.

Le message `ATTENTION g : plancher >= reco` (ou `delta`) signifie que le bruit seul produit déjà toute la dispersion
de g (ou de δ) mesurée sur la reco : l'entrée est mise à 0 et la dispersion générée reste un peu au-dessus de la reco.
C'est le cas normal sur la simulation, où rien ne fait varier le gain d'une trace à l'autre.

La table est ensuite complétée côté vertex par une extrapolation linéaire de q_moy (n_fit derniers points) jusqu'à
`x_max_fac` × le plus grand départ observé, avec σ_loc constant. Le profil moyen est nul avant le dernier zéro qui
précède la chute, et σ_loc est nul là où q_moy l'est.

### 3.5 Complétion des tables (`complete_tables.cpp`, tâche `complete_tables`)

**Diagnostic** de chaque table mesurée (fichier `diagnostic.txt`) :

- a) trop peu de profils : n_profils < `n_bon` ;
- b) calibration non fermée : calibration impossible, fermeture de q_moy > `seuil_rms_q`, de σ_loc >
  `seuil_rms_sigma`, écart généré/reco > `seuil_rel_delta` sur δ ou > `seuil_rel_g` sur g, écart de plus de
  `seuil_noeuds` nœuds par profil, gain de δ > `seuil_gain_delta` ; format 4 : écart relatif généré/reco >
  `seuil_rel_vertex` sur l'une des dispersions du vertex (q0/m, q1/m, q2/m, q1/q2, q0/moy5, lignes `fin_vertex_reco` et
  `fin_vertex_generee`), raison `vertex`, colonne `vtx` de `diagnostic.txt` ;
- c) incohérence avec les autres Z : σ/q (corps), ρ1…ρ4, δ et g de la reco comparés à une tendance en Z (polynôme de
  degré 2 pondéré par N) ; signalé au-delà de `k_mad` × échelle robuste × max(1, √(N_médian / N)) ; forme de q_moy
  comparée à la prédiction des voisins par homothétie : écart rms / max(q_moy) signalé au-delà de
  √(`seuil_forme`² + (`k_forme` × bruit statistique attendu)²). Le bruit attendu est celui de q_moy pour le Z et pour
  ses voisins : moyenne sur la zone mesurée de (σ_loc² + (g_sigma q_moy)² + (pente × σ du décalage)²) / n(x), avec n(x)
  le nombre de profils au point x (corrélations entre nœuds ignorées). Un Z peu peuplé ou au bord (prédit d'un seul
  côté) a donc un seuil plus large. Itératif : le Z le plus écarté (rapport au seuil) est retiré, puis les formes sont
  recalculées. Sur un synthétique dont un Z a une forme volontairement déformée, ce Z est signalé (0,032 pour un seuil de
  0,011) et aucun autre.

`Z_garder` et `Z_remplacer` imposent la décision.

**Synthèse** des Z remplacés ou absents, par une homothétie qui **conserve l'énergie** :

    q_Z(x) = q_v(x / s) / s ,    σ_Z(x) = r_σ · σ_v(x / s) / s ,    x_fin_Z = s · x_fin_v

- s = α(Z) / α(v) ; α est obtenu en enchaînant, entre Z gardés voisins, le facteur s qui superpose au mieux leurs
  q_moy ; log α est interpolé linéairement en log Z entre Z gardés, et extrapolé au-delà par une droite en log Z
  (loi de puissance) sur les `n_bord` Z gardés du bord ;
- l'intégrale de q dx est conservée, donc l'énergie par nucléon et l'ancrage ;
- r_σ : rapport de la tendance de σ/q en Z (cible / voisin), car σ/q n'est pas invariant par homothétie (degré 2 sur
  les Z gardés à l'intérieur, droite sur les `n_bord` Z du bord au-delà, borné à [0,67 ; 1,5]) ;
- entre deux Z gardés : moyenne des deux voisins transformés, pondérée par la proximité en Z ; au-delà : le Z gardé
  le plus proche ;
- A_moy, KE/A min et max : interpolés, extrapolés par une droite (l'intervalle KE/A d'une table extrapolée n'est
  jamais plus étroit que celui du Z gardé le plus proche) ; δ, g, corrélation : interpolés, valeur du Z gardé le
  plus proche au-delà ; ρ : moyenne des voisins, puis même filtre.

Chaque table de sortie porte `origine = mesure` ou `origine = synthese` dans son en-tête.

**Validation** (test « laisser un Z de côté » sur la simulation pad 5 mm, 200 000 événements) : on retire un Z bien
mesuré, on le synthétise, on génère la population reconstruite de ce Z et on la mesure comme la reco. Écarts à la
reco (nœuds par profil, σ/q du résidu, dispersion de g et de δ) :

| Table utilisée | longueur | σ/q | g | δ |
|---|---|---|---|---|
| table mesurée (référence, Z = 34, 44, 56, 63) | 0 à +0,3 % | −5 à +3 % | +4 à +16 % | −14 à +10 % |
| interpolée (Z = 44, 56) | < 0,1 % | +1 à +7 % | +7 à +8 % | −13 à −1 % |
| extrapolée sur 5 Z (Z = 34, 63) | −0,9 à −0,6 % | −8 à −3 % | −4 à 0 % | −9 à +14 % |

Les écarts sur g et δ existent déjà avec les tables mesurées (limite de la calibration, sans effet visible : 0,05 mm
et quelques 0,1 % d'amplitude) ; la synthèse n'en ajoute presque pas.

Limite connue : les profils des tables synthétisées ont 0,5 à 0,8 zéro de moins en fin de profil que la reco (les
derniers nœuds valent quelques 10³ e⁻/cm au lieu de 0), avec le bon nombre de nœuds.

### 3.6 Bilan d'énergie (`energy_check.cpp`)

Sur les fragments étiquetés et contenus : Q / KE_vrai (e⁻/MeV, attendu un peu sous 10⁶ / W à cause du PHD),
E_profil − KE_vrai (MeV) et en %. Sur un fichier produit par `gen_from_table.py`, KE_vrai est l'énergie apparente
cible et l'écart doit être nul (≈ 10⁻¹⁴ %).

---

### 3.7 Partie commune et format 4 (`commun.cpp`, tâches `build_commun` et `build_table`)

Le format 3 décrit chaque Z sans tenir compte de la géométrie de la trace. Les diagnostics (section 8) montrent que
les fluctuations dépendent de la direction du fragment, de la même façon pour tous les Z, et que la fin de profil
vient de la reco (deux couronnes de pads ajoutées au-delà des pads allumés : couronne 1 sous le seuil, couronne 2
nulle). Le format 4 garde les tables par Z et ajoute une **partie commune**, mesurée sur tous les Z ensemble et
découpée seulement en angle (jamais en Z et en angle à la fois), écrite dans `commun.dat`.

**Angles** (direction u du fragment, repère de la reco : plan des pads xy, dérive selon z, rangées selon y) :
incl = atan(|u_z| / √(u_x² + u_y²)), ψ = atan2(|u_x|, |u_y|), p = δ cos(incl) / pas des pads ; seuil d'un pad
ramené à un nœud q_thr = `seuil_pad_e` × p / δ (e⁻/cm ; un pad contient environ 1/p nœuds).

**`build_commun`** : sur tous les fragments étiquetés (les deux fragments de chaque événement, garde-fou appliqué),
avec la table de leur Z (`commun_table_dir`, format 3 ou 4) : décalage et échelle ajustés sur la chute et le corps,
résidu réduit r / σ_loc, puis, centrées sur leur Z :
- variance du corps (rapport à la moyenne du Z, moins 1) ;
- variance aux nœuds 0 à 2 rapportée au corps (idem) ;
- ρ_k du résidu réduit, k = 1 … `noise_max_lag` (moins la moyenne du Z) ;
- position du dernier nœud ≥ q_thr (dernier pad allumé) au-delà de sa position attendue (point où g q_moy(x − sh)
  atteint q_thr), moins la médiane du Z (mm, positif = plus loin vers la fin de trace).

Chacune est décrite par f(incl) + g(ψ) : moyennes par tranche (incl : `commun_n_incl` tranches en quantiles ;
ψ : `commun_n_psi` tranches égales), ajustement alterné, interpolation linéaire entre centres. Après le dernier nœud
≥ q_thr, la suite des nœuds est codée en motif (`0` nœud nul, `v` non nul sous le seuil) ; `commun.dat` donne,
pour `commun_n_motif` tranches d'inclinaison, tous les motifs observés et leurs probabilités, et les quantiles
(`commun_n_quant`) des valeurs `v` / q_thr, séparément pour un `v` qui suit le dernier nœud allumé ou un autre `v`
(contigu) et pour un `v` qui suit un `0`.

**Génération au format 4** (en plus de 3.3 ; détail en 6.4) :
- σ_loc × √(1 + σ_f + σ_g) ; au nœud m = 0, 1, 2, × √(`vertex_facteur_variance_m` × (1 + vertex_f + vertex_g)) ;
- filtre du bruit : ρ_entrée du Z + ρ_f + ρ_g de la case (incl, ψ) la plus proche ;
- bloc vertex : le bruit filtré des nœuds 0, 1, 2 est multiplié par M = L_t L_g⁻¹ (Cholesky), où R_g est la
  corrélation que leur donne le filtre et R_t = R_g + (`vertex_corr_ecart_01`, `_12`, `_02`) : ces trois nœuds ont
  alors les corrélations voulues, sans changer leur variance. Corrélations visées bornées à ± `vertex_corr_max` ; si
  R_t n'est pas définie positive, seule c02 est ramenée dans le domaine permis (c01 et c12, voisines, sont gardées) ;
- fin : coupe après le dernier nœud ≥ κ_p q_thr, κ_p = `seuil_coupe_facteur` × exp(−e/`pente_fin_mm`),
  e = fin_f + fin_g + `sigma_fin_extra_mm` × N(0,1) (mm) ; puis motif tiré dans la tranche d'inclinaison ;
  les nœuds ne sont générés que tant que g q_moy dépasse 0,25 κ_p q_thr.

**Calibration au format 4** (par Z, en plus de 3.4) :
- les 3 nœuds du vertex sont exclus du résidu par x (σ_loc décrit le bruit hors vertex) ;
- `vertex_facteur_variance_0`, `_1`, `_2` : un facteur par nœud, calibré sur la dispersion (σ robuste) de
  q_m / moyenne(q3 … q7) (référence sans nœud du vertex), sécante pour chaque facteur ; q1/q2 et q0/moyenne(q0 … q4)
  sont affichés comme contrôles ;
- `vertex_corr_ecart_01`, `_12`, `_02` : corrélations entre r_i = q_i / moyenne(q3 … q7) déduites des dispersions,
  c_ij = (s_i² + s_j² − s_ij²) / (2 s_i s_j) avec s_ij la dispersion de q_i / q_j ; écart d'entrée +=
  (c_reco − c_généré) / gain, gain par paire estimé par sécante entre deux itérations (gardé s'il est positif, borné à
  [0,2 ; 5], 1 au départ), pas borné à ± 0,3, écart borné à ± 0,9. La corrélation générée dépend aussi des facteurs de
  variance du vertex, calibrés en même temps : la sécante n'est donc qu'approchée ;
- ligne console « bloc vertex » et ligne d'en-tête `bloc_vertex_diag` (paramètres retenus) : ρ_h1 et ρ_h2 moyens du
  filtre, corrélations visées moyennes, fractions des profils dont la case a une corrélation bornée à ± `vertex_corr_max`
  (01, 12, 02), dont c02 a été ramenée, ou laissée sans transformation ; gains de la dernière estimation.
  `trace_calib = 1` : une ligne par itération (écarts, corrélations reco / générée, facteurs, critère) ;
- `seuil_coupe_facteur` : médiane de la position du dernier pad allumé (mesurée comme dans `build_commun`, sur le
  profil moyen réaligné de la reco) ; `sigma_fin_extra_mm` : sa dispersion (variance, pas de 0,5) ;
  `pente_fin_mm` : pente de q_moy au seuil de coupe, recalculée à chaque itération ;
- `x_fin` reste le début du support de q_moy.

La partie commune est centrée sur chaque Z : elle ne dépend pas du niveau calibré des tables, et peut être mesurée
avec les tables au format 3. `complete_tables` recopie la ligne `commun` et interpole en Z les quatre paramètres de
fin et de vertex pour les tables synthétisées.

Test sur un synthétique (directions isotropes ; fins de profil réécrites avec des motifs dont les probabilités
dépendent de l'inclinaison ; excès au vertex croissant avec l'inclinaison) : les probabilités des motifs sont
retrouvées à 0,01 près, la fermeture de σ_loc est comparable au format 3, et l'AUC du classifieur (section 7) passe
de 0,91 (format 3) à 0,56 – 0,63 (format 4). Avec un excès au vertex différent par nœud (nœud 0 : 5 % ; nœuds 1 et
2 : 0,4 %), les dispersions de q_m / moyenne(q3 … q7) sont reproduites à 1 % près.

## 4. Compiler et lancer

### 4.1 Compilation

```
cd ~/T2F/analysis/table_profil/build
cmake ..
make
```

Si drift n'est pas dans `../drift` : `cmake -DDRIFT_DIR=/chemin/vers/analysis/drift ..`.
Après modification de `CMakeLists.txt`, `make` relance cmake tout seul.

### 4.2 Fichier de configuration `table_profil.cfg`

Lignes `clé = valeur`, `#` commence un commentaire. Une clé inconnue, en double ou une valeur illisible est une
erreur. Toute clé peut être surchargée en ligne de commande : `./table_profil ../table_profil.cfg clé=valeur …`.

**Général**

| Clé | Défaut | Rôle |
|---|---|---|
| `input_file` | (obligatoire) | fichier h5 de reco_profil |
| `W_eV` | — | énergie par paire (eV), obligatoire pour toutes les tâches |
| `energy_check`, `noise_check`, `build_commun`, `build_table`, `complete_tables` | 0 | 1 = tâche exécutée (ordre : energy_check, noise_check, build_commun, build_table, complete_tables) |
| `n_events` | 0 | événements traités depuis le début du fichier (0 = tous) |
| `one_fragment` | 1 | 1 = un fragment par événement (lourd ou léger au hasard) ; 0 = les deux |
| `seed` | 12345 | graine (choix du fragment, plafond, calibration) |

**Sélection et ancrage** (build_table et noise_check)

| Clé | Défaut | Rôle |
|---|---|---|
| `eps_ref` | 0.2 | énergie résiduelle au point d'ancrage (MeV/u) |
| `Z_min`, `Z_max` | 0 | Z traités (0 = pas de borne) |
| `require_contained` | 1 | fragments contenus seulement |
| `dkg` | 0 | distance cathode-grille (cm) ; 0 = pas de contrôle |
| `n_skip` | 0 | nœuds retirés côté vertex |

**build_table**

| Clé | Défaut | Rôle |
|---|---|---|
| `output_dir` | (obligatoire) | dossier des tables |
| `n_min` | 20 | profils minimum pour écrire la table d'un Z |
| `n_max_profils` | 0 | plafond de profils par Z, tirage aléatoire (0 = tous) |
| `n_min_pt` | 20 | profils minimum en un point de grille pour qu'il soit mesuré |
| `n_fit` | 10 | points de l'extrapolation côté vertex |
| `x_max_fac` | 1.2 | fin de table = x_max_fac × plus grand départ observé |
| `calib_iter` | 8 | itérations de calibration (0 = mesure seule) |
| `vertex_corr_max` | 0.98 | format 4 : borne des corrélations visées du bloc vertex (dans ]0, 1[) |
| `trace_calib` | 0 | 1 : une ligne par itération de calibration (bloc vertex) |
| `commun_file` | vide | partie commune : vide = tables au format 3 ; sinon tables au format 4 (fichier écrit par build_commun, lu par build_table) |
| `noise_level_frac`, `noise_bulk_frac`, `noise_max_lag`, `noise_n_levels`, `noise_pad_mm` | 0.5, 0.5, 15, 10, 5 | paramètres de l'analyse (communs avec noise_check) ; `noise_max_lag` : corrélation du bruit contrainte jusqu'à cet écart (filtre h de 4 × noise_max_lag + 1 coefficients) |
| `k_aberrant` | 5 | garde-fou contre les profils aberrants (3.1) ; 0 = aucun |

**noise_check**

| Clé | Défaut | Rôle |
|---|---|---|
| `noise_dir` | (obligatoire) | dossier des fichiers de diagnostic |
| `noise_Z` | (obligatoire) | liste de Z, ex. `44, 49, 56` |

**build_commun**

| Clé | Défaut | Rôle |
|---|---|---|
| `commun_table_dir` | (obligatoire) | tables servant au calcul des résidus (format 3 ou 4) |
| `commun_file` | (obligatoire) | fichier écrit (`commun.dat`) ; listes du garde-fou dans `aberrants_commun/` à côté |
| `seuil_pad_e` | 5000 | seuil d'un pad (e⁻) |
| `pad_pitch_cm` | 0.515 | pas des pads (5 mm + 0,15 mm d'inter-pad) |
| `commun_n_incl`, `commun_n_psi` | 12, 9 | tranches d'inclinaison (quantiles) et de ψ (égales) |
| `commun_n_motif`, `commun_n_quant` | 6, 21 | tranches d'inclinaison des motifs, niveaux de quantiles des valeurs `v` |

**complete_tables**

| Clé | Défaut | Rôle |
|---|---|---|
| `complete_input_dir` | `output_dir` | tables à compléter |
| `complete_output_dir` | (obligatoire, ≠ entrée) | tables complétées et `diagnostic.txt` |
| `Z_table_min`, `Z_table_max` | 29, 70 | Z écrits en sortie |
| `n_bon` | 100 | profils minimum pour garder une table |
| `seuil_rms_q`, `seuil_rms_sigma` | 0.005, 0.03 | fermeture maximale de q_moy et de σ_loc |
| `seuil_rel_delta`, `seuil_rel_g` | 0.25, 0.25 | écart relatif généré/reco maximal sur δ et g |
| `seuil_noeuds` | 0.5 | écart maximal de nœuds par profil |
| `seuil_gain_delta` | 1.5 | gain de δ maximal |
| `k_mad` | 5 | seuil de cohérence en Z (en échelles robustes) |
| `seuil_forme` | 0.01 | plancher du seuil de forme (fraction du max de q_moy) |
| `k_forme` | 3 | seuil de forme = √(seuil_forme² + (k_forme × bruit statistique attendu)²) |
| `seuil_rel_vertex` | 0.15 | format 4 : écart relatif généré/reco maximal des dispersions du vertex |
| `n_bord` | 6 | Z gardés utilisés pour les extrapolations |
| `Z_garder`, `Z_remplacer` | vide | décisions imposées, ex. `Z_garder = 49` |

Exemple :

```
input_file  = /Users/…/reco_profil/reco_output/reco_pad5mm_200k.h5
W_eV        = 26.0
build_table = 1
complete_tables = 1
output_dir  = /Users/…/table_profil/tables
complete_output_dir = /Users/…/table_profil/tables_complet
eps_ref     = 0.2
calib_iter  = 8
n_events    = 0
one_fragment = 1
```

### 4.3 Enchaînement typique

```
cd ~/T2F/analysis/table_profil/build
./table_profil ../table_profil.cfg build_table=1 complete_tables=1
```

Tables mesurées dans `tables/`, tables complètes dans `tables_complet/`. Moins d'une minute pour 200 000 événements.

**Format 4** : la partie commune est mesurée avec des tables existantes (format 3 ou 4), puis les tables sont
reconstruites avec elle :

```
cd ~/T2F/analysis/table_profil/build
./table_profil ../table_profil.cfg build_commun=1 build_table=0 complete_tables=0 commun_table_dir=../tables_complet commun_file=../commun/commun.dat
./table_profil ../table_profil.cfg build_table=1 complete_tables=1 commun_file=../commun/commun.dat output_dir=../tables_f4 complete_input_dir=../tables_f4 complete_output_dir=../tables_f4_complet
```

`gen_from_table.py` demande alors `commun_file` dans son `.cfg`.

**Vérification par bouclage** (génération de la même population depuis les tables, puis même analyse) :

```
cd ~/T2F/analysis/table_profil
python3 py/gen_from_table.py py/gen_from_table.cfg
cd build
./table_profil ../table_profil.cfg input_file=../gen.h5 build_table=0 complete_tables=0 noise_check=1 noise_dir=../noise_gen energy_check=1 one_fragment=0
./table_profil ../table_profil.cfg build_table=0 complete_tables=0 noise_check=1 noise_dir=../noise_reco one_fragment=0
```

Comparer, pour chaque Z, les lignes `[noise_check]` de la reco et de gen.h5 (δ, g, σ/q, ρ1, nœuds par profil) ;
`energy_check` sur gen.h5 doit donner un écart nul.

**Listes de profils aberrants pour tous les fragments** (lues par les scripts Python, clé `aberrants_dir`) :

```
cd ~/T2F/analysis/table_profil/build
./table_profil ../table_profil.cfg build_table=0 complete_tables=0 energy_check=0 noise_check=1 one_fragment=0 noise_dir=../aberrants_tous noise_Z=28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70
```

**Figures** (depuis `table_profil`) :

```
cd ~/T2F/analysis/table_profil
python3 py/view_table.py py/view_table.cfg
python3 py/view_noise.py py/view_noise.cfg
```

Les scripts se lancent depuis `table_profil` : les chemins de leurs `.cfg` sont relatifs à ce dossier.

### 4.4 Ce qui est obtenu

| Sortie | Contenu |
|---|---|
| `tables/profil_Z<Z>.dat` | table mesurée d'un Z (format 3 ou 4, section 5) |
| `commun/commun.dat` | partie commune du format 4 (build_commun) |
| `tables/aberrants/aberrants_Z<Z>.txt` | profils écartés par le garde-fou, avec la raison |
| `tables_complet/profil_Z<Z>.dat` | table de chaque Z de Z_table_min à Z_table_max, mesurée ou synthétisée |
| `tables_complet/diagnostic.txt` | une ligne par Z mesuré : grandeurs, résidus à la tendance, forme et son seuil (`seuil_f`), décision, raisons |
| `<noise_dir>/noise_Z<Z>_resume.txt` | résumé de l'analyse : δ, g, σ/q, ρ, longueur, intégrale du résidu |
| `<noise_dir>/noise_Z<Z>_x.txt` | par point de grille : n, q_moy, σ brut, m_al, σ réaligné, σ du résidu |
| `<noise_dir>/noise_Z<Z>_niveau.txt` | σ du résidu par niveau de m_al |
| `<noise_dir>/noise_Z<Z>_rho.txt` | corrélation du résidu entre nœuds (tous, tiers de A, moitiés de trace, brut) |
| `<noise_dir>/noise_Z<Z>_profils.txt` | par profil : A, KE/A, nœuds, décalage, échelle |
| `gen.h5` | profils générés, au format de reco_profil (`frag_KE_true` = KE apparent cible) |
| `view_table.pdf`, `view_noise.pdf` | une page par Z |

Sortie standard de `build_table`, une ligne par Z : profils, KE/A, mesure reco / générée (δ, g, ρ1, nœuds),
fermeture de q_moy et σ_loc, itération retenue ; puis la calibration de δ et g (plancher, gain, entrée retenue).

---

## 5. Format des tables (formats 3 et 4)

Fichier texte. Les lignes qui commencent par `#` forment l'en-tête ; les autres sont des données, 4 colonnes :

    x  n  q_moy  sigma_loc

- `x` : r/A (cm/u), 0 à l'ancrage, croissant (de la fin de trace vers le vertex), pas `dx` constant ;
- `n` : profils mesurés en ce point (0 = point extrapolé, ou table synthétisée) ;
- `q_moy` : profil moyen d'**entrée** du générateur (e⁻/cm) ;
- `sigma_loc` : écart-type du bruit local d'**entrée** (e⁻/cm).

Dans l'en-tête, les valeurs utiles à la génération sont sous la forme `# clé = valeur` :

| Clé | Unité | Rôle |
|---|---|---|
| `Z` | — | numéro atomique |
| `origine` | — | `mesure` ou `synthese` |
| `W` | eV | énergie par paire |
| `delta` | cm | pas des nœuds |
| `eps_ref`, `Q_ref` | MeV/u, e⁻/u | ancrage |
| `A_moy` | u | masse moyenne (seulement pour le pas de grille) |
| `KEsurA_min`, `KEsurA_max` | MeV/u | intervalle d'énergie apparente couvert |
| `x_fin` | cm/u | fin des profils générés |
| `delta_sigma_mm` | mm | écart-type du décalage (paramètre de génération) |
| `g_moyenne`, `g_sigma` | — | moyenne et écart-type de l'échelle |
| `corr_delta_g` | — | corrélation entre décalage et échelle |
| `h` | — | `# h = h_0 h_1 … h_2K` : filtre du bruit local (2K+1 valeurs) ; format 4 : filtre de base, non utilisé |
| `rho_entree` | — | format 4 : `# rho_entree = ρ_1 … ρ_L`, corrélation d'entrée du Z (filtres par case) |
| `commun` | — | format 4 : chemin de la partie commune utilisée (information) |
| `seuil_coupe_facteur` | — | format 4 : κ, coupe de la fin au seuil κ q_thr |
| `pente_fin_mm` | mm | format 4 : déplacement de la fin quand ln(seuil) varie de 1 |
| `sigma_fin_extra_mm` | mm | format 4 : dispersion ajoutée à la fin |
| `vertex_corr_ecart_01`, `_12`, `_02` | — | format 4 : écarts de corrélation du bruit des nœuds 0-1, 1-2, 0-2 par rapport au filtre (bloc vertex) |
| `vertex_corr_max` | — | format 4 : borne des corrélations visées (absente : 0,95, tables antérieures) |
| `vertex_facteur_variance_0`, `_1`, `_2` | — | format 4 : facteurs de variance aux nœuds 0, 1, 2 (une table ancienne à facteur unique `vertex_facteur_variance` est lue avec ce facteur pour les trois nœuds) |

Les lignes `mesure_reco`, `mesure_generee`, `rho_entree`, `rho_filtre`, `calib_*`, `longueur`, `fermeture_*` sont des
informations de contrôle, inutiles à la génération. **Attention** : `delta_sigma_mm` et `g_sigma` apparaissent aussi
dans les lignes `mesure_reco` et `mesure_generee` ; un lecteur doit ignorer ces deux lignes, ou prendre la dernière
occurrence (les paramètres de génération sont écrits après).

---

## 6. Générer un profil pour un triplet (Z, A, KE)

Entrées : Z, A, KE **apparent** en MeV. KE apparent = énergie que l'on mesurerait en intégrant le profil :
si l'on part d'une énergie vraie (GEF), il faut d'abord retirer le PHD et appliquer la résolution en énergie. Les
tables ne les contiennent pas.

Sortie : les valeurs q_m (e⁻/cm) aux nœuds m = 0 … M−1, le nœud 0 au vertex et le nœud m à m δ du vertex ; la trace
s'arrête en M δ (fin du dernier chapeau). Son intégrale δ (q_0/2 + Σ_(m≥1) q_m) vaut exactement KE × 10⁶ / W.

### 6.1 Algorithme

0. **Table** : lire `tables_complet/profil_Z<Z>.dat` : W, δ, `delta_sigma_mm`, `g_moyenne`, `g_sigma`, `corr_delta_g`,
   `x_fin`, `h` (2K+1 valeurs) et les colonnes x_k, q_moy_k, σ_loc_k (k = 0 … N−1, x croissant).
   Vérifier que KE/A est dans [KEsurA_min, KEsurA_max × x_max_fac] environ ; au-delà, voir 6.3.

1. **Énergie par nucléon à parcourir** (e⁻/u) :

       c = KE × 10⁶ / (W × A)

2. **Décalage et échelle** du profil : tirer z1, z2 ~ N(0, 1) indépendants, puis

       δ_mm = delta_sigma_mm × z1                                         (mm)
       g    = g_moyenne + g_sigma × ( ρ z1 + √(1 − ρ²) z2 ),  ρ = corr_delta_g
       sh   = δ_mm / (10 A)                                               (cm/u)

3. **Départ x_d** (position du vertex dans le repère de la table) : on décale et met à l'échelle le profil moyen,
   x'_k = x_k + sh et q'_k = g q_moy_k, et on cumule son intégrale depuis le début de la table (trapèzes, exacte pour
   q linéaire entre points) :

       I_0 = 0 ,   I_k = I_(k−1) + (q'_k + q'_(k−1)) / 2 × (x'_k − x'_(k−1))

   x_d est le point où l'intégrale vaut c. Si I_(j−1) ≤ c ≤ I_j, entre x'_(j−1) et x'_j :

       h_s = x'_j − x'_(j−1),  a = q'_(j−1),  a2 = (q'_j − q'_(j−1)) / (2 h_s),  R = c − I_(j−1)
       t   = 2 R / ( a + √(a² + 4 a2 R) )                     (racine de R = a t + a2 t², t dans [0, h_s])
       x_d = x'_(j−1) + t

   Si c > I_(N−1), l'énergie dépasse la table : x_d = x'_(N−1) et le profil sera faux (voir 6.3).

4. **Nœuds** : pas en x d'un nœud : dxn = δ / A. Les nœuds sont

       x_m = x_d − m × dxn ,   m = 0, 1, 2, …

   tant que x_m − sh > x_fin (et x_m ≥ x'_0). M est le nombre de nœuds retenus. Le nœud 0 est le vertex, le dernier
   nœud est le plus proche de la fin de trace.

5. **Bruit local corrélé** : tirer w_i ~ N(0, 1), i = 0 … M + 2K − 1, et filtrer :

       b_m = Σ_(j=0..2K) h_j × w_(m + 2K − j)          (m = 0 … M−1 ; convolution « valid »)

   b_m est de variance 1 et sa corrélation entre nœuds distants de k vaut `rho_filtre` (k = 1 … K/2).

6. **Valeurs aux nœuds** (interpolation linéaire dans la table ; f(x) = 0 si x < x_0 ; valeur du dernier point si
   x > x_(N−1)) :

       q_m = g × q_moy(x_m − sh) + σ_loc(x_m) × b_m
       q_m = max(q_m, 0)

   Le profil moyen est pris au point décalé x_m − sh, le bruit au point x_m.

7. **Intégrale imposée** :

       I_e = δ × ( q_0 / 2 + Σ_(m≥1) q_m )
       q_m ← q_m × (KE × 10⁶ / W) / I_e

### 6.2 Implémentation (Python, identique à l'algorithme ci-dessus)

```python
import numpy as np

def lire_table(chemin):
    """en-tete (dict cle -> nombre, plus 'h') et colonnes x, q_moy, sigma_loc"""
    hdr = {}
    with open(chemin) as f:
        for ligne in f:
            if not ligne.startswith("#"):
                break
            t = ligne[1:].split()
            if t[:2] == ["h", "="]:
                hdr["h"] = np.array([float(v) for v in t[2:]])
                continue
            if t and t[0] in ("mesure_reco", "mesure_generee", "rho_entree", "rho_filtre"):
                continue                      # mesures et rho : pas utiles a la generation
            for i in range(len(t) - 2):
                if t[i + 1] == "=":
                    try:
                        hdr[t[i]] = float(t[i + 2])
                    except ValueError:
                        pass
    d = np.loadtxt(chemin, comments="#", ndmin=2)
    return hdr, d[:, 0], d[:, 2], d[:, 3]

def generer_profil(hdr, x, q_moy, sigma_loc, A, KE_MeV, rng):
    """profil aux noeuds (noeud 0 au vertex, noeud m a m*delta du vertex), en e-/cm"""
    W, delta = hdr["W"], hdr["delta"]                 # eV, cm
    c = KE_MeV * 1.0e6 / (W * A)                      # e-/u : integrale de q dx a parcourir depuis la fin
    # 1. decalage et echelle du profil
    z1, z2 = rng.normal(), rng.normal()
    rho = hdr["corr_delta_g"]
    d_mm = hdr["delta_sigma_mm"] * z1
    g = hdr["g_moyenne"] + hdr["g_sigma"] * (rho * z1 + np.sqrt(max(0.0, 1.0 - rho * rho)) * z2)
    sh = d_mm / (10.0 * A)                            # cm/u
    # 2. depart x_d : integrale (exacte, q lineaire entre points) de g q_moy(x - sh) depuis le debut de la table = c
    xs, qs = x + sh, g * q_moy
    I = np.concatenate([[0.0], np.cumsum(0.5 * (qs[1:] + qs[:-1]) * np.diff(xs))])
    if c >= I[-1]:
        x_d = xs[-1]                                  # energie au-dela de la table : profil faux, a signaler
    else:
        j = int(np.searchsorted(I, c))                # c dans [I[j-1], I[j]]
        hseg, qa, qb, R = xs[j] - xs[j - 1], qs[j - 1], qs[j], c - I[j - 1]
        a2 = 0.5 * (qb - qa) / hseg
        t = 2.0 * R / (qa + np.sqrt(max(qa * qa + 4.0 * a2 * R, 0.0)))   # racine de R = qa t + a2 t^2
        x_d = xs[j - 1] + min(max(t, 0.0), hseg)
    # 3. noeuds : x_m = x_d - m delta / A, tant que x_m - sh > x_fin (et dans la table)
    dxn = delta / A
    M = int(np.floor((x_d - xs[0]) / dxn)) + 1
    xm = x_d - dxn * np.arange(M)
    xm = xm[xm - sh > hdr["x_fin"]]
    M = len(xm)
    # 4. bruit local correle : b = h * w (filtre symetrique de 2K+1 coefficients)
    h = hdr["h"]
    K = (len(h) - 1) // 2
    w = rng.normal(size=M + 2 * K)
    b = np.convolve(w, h, mode="valid")               # b[m] = somme_j h[j] w[m + 2K - j]
    # 5. profil : moyenne decalee + bruit, borne a 0
    mean = g * np.interp(xm - sh, x, q_moy, left=0.0, right=q_moy[-1])
    sig = np.interp(xm, x, sigma_loc, left=0.0, right=sigma_loc[-1])
    q = np.clip(mean + sig * b, 0.0, None)
    # 6. integrale imposee : delta (q_0 / 2 + somme_(m >= 1) q_m) = KE / W
    I_e = delta * (0.5 * q[0] + q[1:].sum()) if M > 0 else 0.0
    if I_e > 0.0:
        q *= (KE_MeV * 1.0e6 / W) / I_e
    return q

# exemple : un fragment Z = 44, A = 108, KE apparent = 105 MeV
hdr, x, q_moy, sigma_loc = lire_table("tables_complet/profil_Z44.dat")
rng = np.random.default_rng(1)
profil = generer_profil(hdr, x, q_moy, sigma_loc, 108, 105.0, rng)
# profil[m] : e-/cm au noeud m, a m * delta cm du vertex ; longueur de trace len(profil) * delta cm
```

Le même algorithme est implémenté en C++ dans `gen_profile` (`src/table_local.cpp`) et en Python dans
`py/gen_from_table.py`, qui sert de référence pour les tests de bouclage (ce dernier cherche x_d sur une grille
fine au lieu de la résolution exacte du point 3 ; la différence est négligeable).

### 6.3 Points d'attention

- **Énergie hors de la table** : la table couvre jusqu'à environ `KEsurA_max` × `x_max_fac`. Un fragment plus
  énergétique part du bout de la table (point 3) : son profil est trop court puis remis à l'échelle, donc faux.
  Compter ces cas ; s'ils sont fréquents pour un Z, reconstruire les tables avec un `x_max_fac` plus grand.
- **Énergie très basse** : si KE/A < eps_ref, le départ est avant l'ancrage, dans la chute : le profil est valide
  mais court.
- **Tables synthétisées** (`origine = synthese`) : voir 3.5 pour la précision attendue ; au-delà de 6 Z du dernier Z
  gardé (Z = 69, 70), l'extrapolation n'a pas été testée.
- **Reproductibilité** : le profil dépend des 2 + M + 2K tirages N(0,1) consommés dans cet ordre (z1, z2, puis w) ;
  format 4 : z1, z2, z3 (fin), w, puis le motif et les valeurs `v`.
- **Une seule table par Z** : la dépendance en A et en KE passe par x = r/A et par le point de départ x_d ; il n'y a
  pas de table par A.

---

### 6.4 Format 4

Entrées supplémentaires : la direction u du fragment (même repère que la reco) et `commun.dat`. Étapes (référence :
`py/gen_from_table.py`, clé `commun_file`, et `gen_profile` dans `table_local.cpp`) :

1. incl, ψ, p, q_thr comme en 3.7 ; fonctions f + g interpolées linéairement entre centres (valeur du bord au-delà) ;
2. tirages z1, z2 (δ, g) comme au format 3, puis z3 : e = fin_f(incl) + fin_g(ψ) + `sigma_fin_extra_mm` z3 (mm) ;
   κ_p = `seuil_coupe_facteur` × exp(clamp(−e / `pente_fin_mm`, −1,5, 1,5)) ;
3. départ x_d et nœuds comme au format 3, mais la génération s'arrête aussi au premier nœud (après le nœud 0) où
   g q_moy(x_m − δ_mm/(10A)) < 0,25 κ_p q_thr ;
4. σ_m = σ_loc(x_m) × √max(0,1 ; 1 + σ_f + σ_g) ; au nœud m = 0, 1, 2, en plus × √(`vertex_facteur_variance_m` ×
   max(0,1 ; 1 + vertex_f + vertex_g)) ;
5. filtre h de la case (incl, ψ) la plus proche des centres : construit (même algorithme que 6.1) à partir de
   ρ_k = `rho_entree`_k + rho_f_k(case incl) + rho_g_k(case ψ) ; bloc vertex : avec ρ_h1 = Σ h_j h_(j+1),
   ρ_h2 = Σ h_j h_(j+2), R_g = [[1, ρ_h1, ρ_h2], [ρ_h1, 1, ρ_h1], [ρ_h2, ρ_h1, 1]], R_t = R_g + écarts (01, 12, 02,
   bornés à ± `vertex_corr_max`) ; si R_t n'est pas définie positive, c02 est ramenée à
   c01 c12 ± 0,95 √((1 − c01²)(1 − c12²)) ; sans transformation si R_g ou R_t reste non définie positive ; le bruit filtré (b_0, b_1, b_2) est remplacé par L_t L_g⁻¹ (b_0, b_1, b_2) ;
6. valeurs bornées à 0, intégrale imposée ; coupe après le dernier nœud ≥ κ_p q_thr ; motif tiré dans la tranche
   d'inclinaison (`motifs_bornes`) avec les probabilités cumulées de `commun.dat` ; chaque `0` ajoute un nœud nul,
   chaque `v` un nœud de valeur u × q_thr, u tiré dans les quantiles `v_contigu` ou `v_apres_zero` (interpolation
   linéaire, niveau uniforme) ; intégrale imposée à nouveau.

## 7. Test par classifieur (reco contre généré)

`py/adv_test.py` est un test à deux échantillons par classifieur (C2ST) : pour chaque Z, un gradient boosting
(scikit-learn) apprend à distinguer les profils reconstruits des profils générés depuis les tables pour la **même
population** (Z, A, KE, produite par `gen_from_table.py`). L'AUC sur des échantillons de test (validation croisée)
mesure la différence : **0,5 = indiscernable**. Un témoin (reco contre reco, deux moitiés au hasard) donne le niveau
de 0,5 réel avec la statistique disponible.

Le classifieur travaille sur une cinquantaine de variables résumées, calculées de la même façon des deux côtés :
longueur, zéros en fin de profil, vertex, forme de la chute, profil ancré à quelques abscisses, et bruit (résidu au
lissage : écart-type, asymétrie, aplatissement, autocorrélations jusqu'à 15 nœuds). Les variables qui trahissent la
génération sont classées par importance (perte d'AUC quand on mélange la variable).

`masquer_zeros_fin = 1` retire des deux côtés les nœuds nuls en fin de profil (différence déjà connue pour les tables
synthétisées), pour voir ce qui reste derrière.

```
cd ~/T2F/analysis/table_profil
perl -pe 's#^table_dir\s*=.*#table_dir = tables_complet#; s#^output\s*=.*#output = gen_adv.h5#; s#^Z_list\s*=.*#Z_list = 34, 40, 44, 49, 56, 63#' py/gen_from_table.cfg > py/gen_adv.cfg
python3 py/gen_from_table.py py/gen_adv.cfg
python3 py/adv_test.py py/adv_test.cfg
```

Sorties : `adv_test.txt` (AUC par Z, témoin, variables les plus discriminantes avec leurs médianes reco / généré) et
`adv_test.pdf` (par Z : importances, sortie du classifieur, histogrammes des six variables les plus discriminantes).

Ce test dit **où** les profils diffèrent ; il ne dit pas si la différence gêne la tâche finale (estimation de Z, A,
ν) : c'est le rôle du test de transfert (entraîner sur le généré, tester sur la reco).

---

## 8. Diagnostics des fluctuations

### 8.1 `py/fluct_diag.py` : par Z

Pour chaque profil (un fragment par événement), la moyenne μ_m = g q_moy(x_m − sh) est ajustée comme dans
`noise_check` (décalage sur la chute, échelle sur le corps) ; résidu r_m = (q_m − μ_m) δ en électrons par nœud.

1. **Variance du corps** : σ² = a_Z + b n + c n² (n : charge moyenne du nœud), b et c communs à tous les Z, puis
   a_Z = a₀ + k_B Z² (terme constant + straggling de Bohr). b correspond à Fano, c à une fluctuation proportionnelle à
   la charge.
2. **Structure du résidu**, par Z : `var_corps` (résidu divisé par le modèle ci-dessus, ajusté sur ces mêmes profils :
   vaut 1 par construction) ; `var_tab` (résidu divisé par σ_loc de la table ; σ_loc est une entrée du générateur,
   pas une mesure : comparer à la même grandeur sur les profils générés) ; asymétrie, aplatissement ; variance au
   vertex (nœuds 0 à 2) rapportée au corps ; position de la fin de trace et du vertex ; `zf_moy` (nombre moyen de
   nœuds nuls en fin de profil) et `zf_frac` (fraction de profils qui finissent par un zéro) ; autocorrélations.
3. **Autocorrélation par charge locale**, tous Z : chaque paire de nœuds (m, m + k) est classée selon la charge
   moyenne des deux nœuds (quarts de la distribution des charges du corps).
4. **Distance à la fin du profil** (partie 3 du rapport) : la reco relâche le lissage en fin de trace (pénalité ×
   `lam_end_fac` pour les nœuds à l ≥ L_base − `lam_end_zone`). Distance d = (i_lit − m) δ, i_lit = dernier nœud
   ≥ q_thr = `seuil_pad_e` × p / δ ; nœuds après i_lit et nœuds du vertex exclus. Par tranche de d (`distances_fin`) :
   variance et σ robuste² de t = r / σ_loc (table), ρ1, ρ2 (paires dans la tranche). Si le fichier a les attributs
   `lam_end_zone` et `lam_end_fac` (sortie de prod_refine), la position L_base − lam_end_zone est donnée en distance d.

Le script accepte aussi le h5 de `gen_from_table.py` comme `reco_file` : les mêmes grandeurs, reco contre généré.

```
cd ~/T2F/analysis/table_profil
python3 py/fluct_diag.py py/fluct_diag.cfg
```

Clés : `reco_file`, `table_dir`, `Z_list` (obligatoires), `n_events` (0), `n_max` (20000), `n_niveaux` (10),
`max_lag` (15), `seed`, `output` (fluct_diag), `aberrants_dir`, `distances_fin` (0, 0.6, 1.2, 1.8, 2.4, 3.6 cm),
`pad_pitch_cm` (0.515), `seuil_pad_e` (5000).

### 8.2 `py/angle_diag.py` : en fonction de la géométrie, tous Z ensemble

Question : les fluctuations (vertex, fin de trace, bruit du corps, décalage, échelle) dépendent-elles de la direction
de la trace ou de la position du vertex par rapport aux pads ? Pour ne jamais découper à la fois en Z et en angle,
chaque grandeur d'un profil est exprimée en **écart à sa moyenne sur les profils du même Z**, puis moyennée par
tranche d'une variable d'angle, tous Z ensemble ; légers et lourds aussi séparément.

Variables (direction u du fragment : u0 pour le fragment 0, u1 pour le fragment 1 ; vertex v ; plan des pads xy,
dérive selon z, rangées selon y) :

| Variable | Définition |
|---|---|
| psi | atan2(\|u_x\|, \|u_y\|) en degrés, de 0 (le long des rangées) à 90 |
| phase | ((v_x − `phase_origine_cm`) mod `pad_pitch_cm`) / `pad_pitch_cm`, de 0 à 1 |
| incl | atan(\|u_z\| / √(u_x² + u_y²)) en degrés |

Grandeurs par profil : `vtx2` (variance réduite aux nœuds 0 à 2 / corps), `vtx_e0` (résidu réduit au nœud 0),
`var_tab` (variance du corps / σ_loc²), `rho1`, `rho3` (corps), `zf` (nœuds nuls en fin), `fin_mm` (dernier nœud non
nul par rapport à x_fin + décalage), `delta_mm` (|décalage − médiane du Z|), `g`.

Pour chaque tranche : effectif et écart moyen à la moyenne du Z ; pour chaque grandeur, le χ² réduit de la constance
en angle (erreurs statistiques) : ≈ 1, pas de dépendance visible ; ≫ 1, dépendance à modéliser. Test sur un
synthétique où l'excès au vertex dépend de psi et l'échelle de la phase : χ² de 296 (vtx2 contre psi) et 645
(g contre phase), entre 0,35 et 1,3 pour l'inclinaison.

```
cd ~/T2F/analysis/table_profil
python3 py/angle_diag.py py/angle_diag.cfg
```

| Clé | Défaut | Rôle |
|---|---|---|
| `reco_file`, `table_dir`, `Z_list` | (obligatoires) | comme fluct_diag |
| `n_events` | 0 | événements lus (0 = tous) |
| `n_max` | 5000 | profils au plus par Z (les deux fragments d'un événement peuvent être pris) |
| `pad_pitch_cm` | 0.515 | pas des pads en x, dans l'unité de `vertex` |
| `phase_origine_cm` | 0.2575 | origine de la phase (une erreur décale seulement l'axe) |
| `n_psi`, `n_phase`, `n_incl` | 9, 10, 6 | tranches (égales pour psi et phase, quantiles pour incl) |
| `seuil_pad_e` | 5000 | seuil d'un pad (e⁻), pour séparer pads allumés et couronne 1 |
| `seed`, `output`, `aberrants_dir` | 12345, angle_diag, (vide) | |

Sorties : `angle_diag.txt` (tableaux par variable et par population, χ² réduits) et `angle_diag.pdf` (une page par
variable : les neuf grandeurs en fonction de l'angle, tous, légers, lourds ; distributions des variables d'angle).

**Réduction à une variable.** Pour construire le modèle sans découper les données en cases, le script cherche une
variable géométrique unique qui explique les dépendances en inclinaison et en ψ : p = δ cos(incl) / pas (longueur
d'un nœud projetée sur le plan des pads ; ne dépend que de l'inclinaison) et p_y = δ |u_y| / pas (avance d'un nœud
d'une rangée à l'autre). Modèles comparés : aucun, f(p), f(p_y), f(incl) + g(ψ), chaque f étant une fonction lisse
(moyennes sur 12 tranches, interpolation linéaire). La fonction est ajustée sur une moitié des profils, au hasard ;
le χ² de constance du reste en inclinaison et en ψ est mesuré sur l'autre moitié. La ligne `ref` donne le même
calcul sur des grandeurs mélangées entre profils, c'est-à-dire le niveau du seul bruit de la fonction ajustée (de
0,2 à 5 environ sur le synthétique) : un modèle suffit si son χ² est de l'ordre de sa référence. Sur un synthétique
où l'excès au vertex dépend de ψ, f(p) laisse un χ² de 141 en ψ, f(incl) + g(ψ) 1,4 (référence 1,2) ; quand il
dépend de l'inclinaison seule, f(p) suffit (0,8 et 1,4). Le rapport donne aussi ρ(k) (k = 1 à 15) et la distribution
de la fin de trace (quantiles de la position du dernier nœud non nul, fractions de 0, 1, 2, 3, 4 zéros ou plus) par
tranche de p et de p_y.

**Fin de profil.** La reco ajoute deux couronnes de pads au-delà des pads allumés : couronne 1, charges libres mais
sous le seuil ; couronne 2, charges nulles (les zéros de fin). Un pad contient environ 1/p nœuds de charge q δ ; le
seuil d'un pad (`seuil_pad_e`, 5000 e⁻ par défaut) correspond donc à q_thr = seuil_pad_e × p / δ (e⁻/cm) par nœud
(partage de charge entre pads ignoré). Pour chaque profil : `fin_lit` (dernier nœud ≥ q_thr, dernier pad allumé),
`n_c1` (nœuds non nuls sous q_thr qui suivent), zéros de fin. Le rapport donne la répartition jointe (n_c1, zéros),
les valeurs des nœuds de la couronne 1 rapportées à q_thr, la position de fin_lit, la longueur de la couronne 1 non
nulle, les profils longs (dernier nœud non nul à plus de 3 mm au-delà de la médiane du Z) comparés aux autres, et
ces grandeurs par tranche de p et de p_y. Positions comptées vers la fin de trace : positif = trace plus longue
(attention : `fin_mm` et `fin_lit_mm` des tableaux par angle sont en x, où négatif = plus loin).

**Dépendance en A à l'intérieur d'un Z.** Pour chaque grandeur (centrée sur son Z) : moyenne des profils dont A est
sous la médiane de leur Z et de ceux au-dessus, et pente commune par u de A − moyenne des A du Z, avec son erreur et
t = pente / erreur. Sur un fichier de `gen_from_table.py`, les fragments sont appariés au hasard : le découpage léger /
lourd n'y a pas de sens, celui-ci si.

**Motifs de fin.** Après le dernier nœud ≥ q_thr, la suite des nœuds est codée en motif ('0' nœud nul, 'v' nœud non
nul sous le seuil), par exemple `00`, `v00` ou `00v`. Le rapport donne, pour tous les profils puis par tranche de p,
le nombre de motifs distincts, la couverture des 1, 3, 5, 10, 15 et 30 motifs les plus fréquents, et les 15 premiers
avec leur fréquence.
