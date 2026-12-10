#pragma once

// ---------------------------------------------------------------------------
// etude_residu, etape 6 (etude temporaire) : diagnostic de la fin des profils reconstruits.
//
// Dans la reco (refine_geom.py / prod_refine.py), la grille ajustee d'un fragment s'arrete a
//   L = (abscisse du dernier pad fort) / u_xy + lmargin (+ rallonges dL) ; n_grid = ceil(L / delta) + 1 noeuds.
// Depuis "prod_refine 3", le profil sauve est tronque : il s'arrete au dernier noeud positif (coupure au premier
// noeud <= 0 apres le maximum) ; n = noeuds sauves, n_cut = n_grid - n noeuds retires, dont n_pos_cut > 0.
// Fichiers plus anciens : n_grid = n, n_cut = 0, end_pos NaN (recalcules ici).
// Pour chaque fragment retenu, on mesure :
//   nz_fin   : zeros exacts consecutifs en fin du profil sauve (0 attendu apres troncature) ;
//   nz_int   : zeros exacts ailleurs (controle) ;
//   d10, d25 : distance (mm) entre le dernier noeud SAUVE et le passage sous 10 % (25 %) du maximum
//              (end_pos10/25 du fichier ; recalcule si absent) ; negatif si le dernier noeud est au-dessus du seuil ;
//   q_der    : dernier noeud sauve / maximum du profil ;
//   arrondi  : (n_grid - 1) delta - (L_base + dL), en mm : terme d'arrondi de la grille (attendu dans [0, delta[) ;
//   n_pred   : ceil((L_base + dL) / delta) + 1, compare a n_grid (controle de la lecture de la grille) ;
//   ecart10  : end_pos10 recalcule ici (profil sauve + zero au noeud coupe) - end_pos10 du fichier (mm, controle).
// Sorties (dossier etape6) : fin_profils.txt (une ligne par fragment), resume_fin.txt (par tranche d'inclinaison).
// ---------------------------------------------------------------------------

#include "etude_frag.hpp"

#include <map>
#include <random>
#include <string>
#include <vector>

void etude_fin(const std::vector<EtudeFrag>& F, double delta, const EtudeParams& par, const std::string& dir);

// ---------------------------------------------------------------------------
// etape 7 (etude temporaire) : distribution de la position de fin, pour le tirage de n dans le generateur.
//   dend = 10 A (x_fin - fin mediane du Z) (mm le long de la trace, repere de l'ancrage total ; x_fin = x[n-1] -
//   delta / A) ; a Q fixe, le vertex est fixe, donc tirer dend revient a tirer n.
//   Pour chaque Z : groupe Z +- dz, dz = premiere valeur de fin_dz_liste telle que chaque (region de KE/A, tranche
//   d'inclinaison) ait au moins fin_n_min fragments non rallonges ; 3 regions de KE/A apparent a effectifs egaux
//   dans le groupe. Par (region, tranche, rallonge) : N, fraction de rallonges, moyenne, sigma, asymetrie,
//   aplatissement, pente contre KE/A et sigma residuel, sigma en x (cm/u).
//   Distribution reduite z = (dend - moyenne) / sigma de la classe (chaque fragment dans la classe de son Z) :
//   quantiles, en commun, par tranche, et pour les rallonges.
//   Sorties (dossier etape7) : fin_classes.txt, fin_reduite.txt ; resume en console.
// ---------------------------------------------------------------------------
void etude_fin7(const std::vector<EtudeFrag>& F, double delta, const EtudeParams& par, const std::string& dir);

// ---------------------------------------------------------------------------
// etape 8 (etude temporaire) : test du tirage de n.
//   Donneurs : fragments des evenements impairs ; cibles : evenements pairs, dont on ne garde que Z, A, Q (donc la
//   position du vertex) et l'inclinaison. L = 10 A (x_vertex - fin mediane du Z des donneurs) (mm) ; phase de la
//   cible = partie fractionnaire de L / pas (pas = 10 delta mm) ; phase d'un donneur = partie fractionnaire de
//   dend / pas. Classes (groupe de Z, region de KE/A, tranche) construites comme l'etape 7, sur les donneurs.
//   Tirage avec phase : donneur de la classe a +- fin_phase de phase (fenetre doublee tant qu'il y a moins de
//   fin_k_min candidats) ; n = arrondi((L - dend du donneur) / pas). Tirage sans phase (comparaison) : donneur de
//   la classe au hasard, meme formule. fin_n_tirages tirages par cible.
//   Comparaison au n reel : k = n - arrondi(L / pas) ; histogrammes par classe (chi2 a deux echantillons), par
//   tranche et en tout ; dend par tranche de phase ; fraction de rallonges.
//   Sorties (dossier etape8) : fin_test_classes.txt, fin_test_k.txt, fin_test_phase.txt ; resume en console.
// ---------------------------------------------------------------------------
void etude_fin8(const std::vector<EtudeFrag>& F, double delta, const EtudeParams& par, const std::string& dir);

// ---------------------------------------------------------------------------
// tirage de la fin (donc de n) pour le generateur complet (etape 5, cible_complete = 1), comme l'etape 8 :
// classes et fins medianes construites sur les donneurs (evenements impairs) ; pour une cible, donneur de sa classe
// (groupe de Z, region de KE/A, tranche) a +- fin_phase de phase ; n = arrondi((L - dend du donneur) / pas).
// dend (mm, par rapport a la fin mediane des donneurs du Z) est calcule pour tous les fragments.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// etape 9 (etude temporaire) : donnees pour l'extrapolation a grand KE/A.
//   Couverture par Z (KE/A, n, x et eps maximum ou le profil moyen est mesure) ; profil moyen et moyenne / ecart-type
//   de case en fonction de x et de eps (energie apparente restante par nucleon = W x integrale du profil moyen depuis
//   la fin, definition de l'ancrage), pour tous les profils (jeu 0) et pour ceux de KE/A <= quantile extrap_frac
//   de leur Z (jeu 1, profil moyen recalcule) : le script etude_extrap.py ajuste les lois sur le jeu 1 et les
//   compare au jeu 0 sur la plage cachee (fausse extrapolation).
//   Effet du vertex : residus bruts r = q - mu ; par case, moyenne et ecart-type sur les noeuds du corps (indice
//   depuis le vertex >= extrap_m0) ; pour les 12 premiers noeuds, z = (r - moyenne corps) / ecart-type corps,
//   moyenne et ecart-type par (Z, tranche, m).
//   Pour l'extrapolation en Z (etude_trace11.py) : profil moyen sur la grille fine (mu_fin.txt) ; par Z, position de
//   fin x_fin (mediane), quantiles de dend, fraction rallongee, pente de dend en KE/A (fin_z.txt) ; quantiles de dend
//   par case de phase du vertex (fin_phase.txt).
//   Sorties (dossier etape9) : couverture.txt, mu_eps.txt, mu_fin.txt, fin_z.txt, fin_phase.txt, vertex_cases.txt,
//   vertex_g.txt.
// ---------------------------------------------------------------------------
struct ZMoyenne;
void etude_fin9(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                const std::string& dir);

// ---------------------------------------------------------------------------
// etape 10 (etude temporaire) : dependance du residu normalise corps (residu_norm_corps) des 11 derniers noeuds et des
// extrap_m0 premiers a KE/A et a la position de fin dend (mm) : par Z (groupe Z +- 2) et tranche d'inclinaison,
// regression z' = a + b (KE/A - moy) + c (dend - moy) ; sorties : regressions.txt (dossier etape10), resume en console.
// ---------------------------------------------------------------------------
void etude_fin10(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                 const std::string& dir);

class TirageFin {
public:
    struct Groupe { int dz; std::vector<double> bornes; std::vector<std::vector<size_t> > cl; };
    void construit(const std::vector<EtudeFrag>& F, double delta_cm, const EtudeParams& par);
    // donneur de fin pour le fragment i (seuls Z, A, KE/A, inclinaison et vertex x[0] sont lus) ; -1 si impossible ;
    // n_gen : noeuds de la cible ; dend_gen : sa position de fin (mm)
    long tire(const std::vector<EtudeFrag>& F, size_t i, std::mt19937& rng, int& n_gen, double& dend_gen) const;
    std::vector<double> L, dend;   // par fragment (NaN si son Z n'a pas de donneurs)
private:
    static const int NR = 3;
    int region(const Groupe& gr, double keA) const;
    double delta, pas, phase;
    int NI, k_min;
    std::vector<double> ei;
    std::vector<int> tr;
    std::map<int, double> med;
    std::map<int, Groupe> groupes;
};
