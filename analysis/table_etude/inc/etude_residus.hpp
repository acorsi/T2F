#pragma once

// ---------------------------------------------------------------------------
// etude_residu : profil moyen par Z et residus aux noeuds (commun aux etapes 1 et 2)
//   grille en x de pas delta / A_moy(Z) (cases de position, sorties) ; mu(x) calcule sur une grille
//   mu_sous_pas fois plus fine : profils interpoles lineairement aux points de grille (q = 0 apres la fin
//   du profil, non couvert au-dela du vertex), defini si n >= n_min_pt ;
//   residu au noeud m : r_m = q_m - mu(x_m), mu interpole entre les deux points voisins (pas
//   d'interpolation du residu) ; case du noeud : point de grille le plus proche ;
//   par case : moyenne et ecart-type du residu (defini si au moins n_min_pt noeuds) ;
//   residu reduit e_m = (r_m - moyenne de la case) / ecart-type de la case.
// Ancrage :
//   "fin"   : positions de etude_select (integrale du profil depuis sa fin = Q_ref) ;
//   "total" : le noeud du vertex est place la ou l'integrale du profil moyen depuis la fin vaut la charge du
//             profil par nucleon Q/A (charge connue : rien ne depend du bruit), noeuds a delta / A vers la fin ;
//             origine x = 0 ou l'integrale du profil moyen vaut Q_ref ; profil moyen et placement iteres
//             ancrage_iter fois, en partant de l'ancrage fin. Les x des fragments sont modifies ;
//   "fixe"  : positions x des fragments utilisees telles quelles (etape 4, apres decalage).
// Facteur c des fragments (cnorm, 1 hors etape 4) : profil moyen calcule sur q / c, residu r = q - c mu(x).
// ---------------------------------------------------------------------------

#include "etude_frag.hpp"

#include <map>
#include <string>
#include <vector>

struct ZMoyenne {
    int Z;
    long N;                       // profils du Z
    double A_moy, dx, mu_max;
    std::vector<double> xg;       // points de grille (cm/u)
    std::vector<long> nmu;        // profils couvrant le point
    std::vector<double> mu;       // profil moyen (NaN si nmu < n_min_pt)
    std::vector<long> rn;         // noeuds dans la case
    std::vector<double> mres;     // moyenne du residu dans la case (NaN si rn < n_min_pt)
    std::vector<double> sres;     // ecart-type du residu dans la case (NaN si rn < n_min_pt)
    std::vector<double> xf, muf;  // grille fine et profil moyen sur cette grille
    double dxf;
    double xfin_ext;              // test B (Z caches) : position mediane de fin extrapolee (cm/u) ; NaN sinon
};

// pour chaque Z avec au moins n_min profils : remplit M[Z] et, pour ses fragments, r, e, mun et b ;
// les fragments des autres Z gardent r, e, mun et b vides
void etude_residus(std::vector<EtudeFrag>& F, double delta, const EtudeParams& par, const std::string& ancrage,
                   std::map<int, ZMoyenne>& M);
