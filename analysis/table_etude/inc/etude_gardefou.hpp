#pragma once

// ---------------------------------------------------------------------------
// etude_residu : garde-fou contre les profils aberrants
//   chi2 d'un profil : moyenne de e_m^2 (residu reduit) sur ses noeuds ou e est defini ;
//   la distribution de chi2 est tres dissymetrique : le seuil est pris sur log(chi2), tous Z ensemble :
//   mediane + k x 1.4826 x (mediane des ecarts absolus) ; un profil au-dela est ecarte.
//   Les profils des Z non analyses (e vide) ne sont pas touches.
// Fichiers : dir/aberrants.txt (liste des profils ecartes), dir/gardefou_chi2.txt (histogramme de log10 chi2).
// ---------------------------------------------------------------------------

#include "etude_frag.hpp"

#include <string>
#include <vector>

struct GardeFou {
    long n_teste, n_ecarte;
    double seuil_chi2;        // seuil sur chi2
    GardeFou() : n_teste(0), n_ecarte(0), seuil_chi2(0.0) {}
};

// ecarte les profils aberrants de F (k > 0) ; renvoie le bilan
GardeFou etude_gardefou(std::vector<EtudeFrag>& F, double k, const std::string& dir);
