#pragma once

// ---------------------------------------------------------------------------
// etude_residu, etape 2 : correlations du residu reduit, en separant les effets de position,
// d'angle, de longueur et de Z.
//   residu reduit e (etude_residus) ; paire (m, m - lag) : noeud m cote fin, noeud m - lag vers le vertex ;
//   k_fin = n - 1 - m (noeud m compte depuis la fin, 0 = dernier noeud), k_vtx = m - lag (noeud vers le
//   vertex compte depuis le vertex, 0 = noeud du vertex) ;
//   interieur : k_fin >= interieur_fin et k_vtx >= interieur_vertex (les deux noeuds loin des deux bords).
// Tables (fichiers texte dans le dossier donne) :
//   tranches.txt        bornes des tranches d'inclinaison (quantiles) et de psi, p moyen
//   rho_interieur.txt   rho(lag) interieur par Z et tranche d'inclinaison (Z = 0 : tous ; tranche -1 : toutes),
//                       avec les moities paire et impaire (indice d'evenement) comme reference de bruit
//   rho_psi.txt         rho(lag) interieur, tous Z, par tranche d'inclinaison et de psi
//   rho_fin.txt         rho(k_fin, lag), par Z (toutes tranches) et, tous Z, par tranche d'inclinaison
//   rho_vertex.txt      rho(k_vtx, lag), idem
//   rho_longueur.txt    rho(lag) interieur par Z et nombre de noeuds (toutes tranches)
//   sigma_mu.txt        ecart-type du residu brut et mu par Z, tranche d'inclinaison et case de x
// ---------------------------------------------------------------------------

#include "etude_frag.hpp"
#include "etude_residus.hpp"

#include <map>
#include <string>
#include <vector>

void etude_etape2(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta,
                  const EtudeParams& par, const std::string& dir);
