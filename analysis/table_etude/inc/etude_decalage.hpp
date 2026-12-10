#pragma once

// ---------------------------------------------------------------------------
// etude_residu, etape 4 : decalage du front de chute par profil (ancrage total)
//   modele : q_m = c mu_Z(x_m - s), x_m positions de l'ancrage total, s decalage du profil (rigide), c tel que
//   la charge du modele, somme w_m c mu(x_m - s) (w_0 = delta/2, w_m = delta), vaille la charge Q du profil ;
//   s ajuste par moindres carres sur les n_fit_fin derniers noeuds et le point de fin (q = 0, delta / A apres
//   le dernier noeud) : balayage de -s_max_mm a +s_max_mm (pas 0.25 mm), puis parabole ;
//   puis x <- x - s, profil moyen recalcule sur les profils decales (q / c), et on recommence (dec_iter fois) ;
//   residu final : r = q - c mu(x - s).
// Fichiers : dir/decalage.txt (par Z et par tranche d'inclinaison), dir/decalage_hist.txt (histogramme de s).
// ---------------------------------------------------------------------------

#include "etude_frag.hpp"
#include "etude_residus.hpp"

#include <map>
#include <string>
#include <vector>

// F et M en entree : apres etude_residus (ancrage total) ; en sortie : x decales, s, cnorm, M et residus recalcules
void etude_decalage(std::vector<EtudeFrag>& F, std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                    const std::string& dir);
