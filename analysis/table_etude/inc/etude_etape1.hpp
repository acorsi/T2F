#pragma once

// ---------------------------------------------------------------------------
// etude_residu, etape 1 : etat des lieux
//   - distribution du nombre de noeuds (globale, par Z, par tranche d'inclinaison)
//   - etendue des profils en x = r/A (fin et vertex), par Z
//   - par Z (au moins n_min profils) : profil moyen mu(x), residu r_m = q_m - mu(x_m) aux noeuds
//     (sans interpolation du residu), sa moyenne et son ecart-type par position, et la correlation
//     rho(x, ecart) entre noeuds d'un meme profil distants de 1 .. max_lag noeuds
// Fichiers texte dans output_dir.
// ---------------------------------------------------------------------------

#include "etude_frag.hpp"
#include "etude_residus.hpp"

#include <map>

#include <vector>

// M : profils moyens et residus calcules par etude_residus (Z avec au moins n_min profils)
void etude_etape1(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta,
                  const EtudeParams& par);
