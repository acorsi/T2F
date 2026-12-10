#pragma once

// ---------------------------------------------------------------------------
// etude_residu, etape 3 : modes propres, gaussianite et test du modele simple (ancrage total)
//   cellule = (tranche d'inclinaison, nombre de noeuds n), tous Z ; un profil y entre si son residu reduit e est
//   defini sur ses n noeuds ; noeud m = 0 au vertex.
//   Par cellule (au moins n_min_cov profils) :
//     - matrice de correlation C (n x n) de e, valeurs et vecteurs propres (Jacobi) ;
//     - moments par noeud (moyenne, ecart-type, asymetrie, aplatissement en exces) ;
//     - coefficients des n_modes premiers modes, c_k = v_k . z / racine(lambda_k) (z : e centre reduit par noeud) :
//       asymetrie, aplatissement en exces, correlation des carres entre les modes 1, 2, 3 (independance) ;
//     - modele simple M : correlation entre les noeuds i < j (ecart L = j - i ; k_fin = n - 1 - j, k_vtx = i) :
//         k_fin < bord_fin_modele      : rho_fin(k_fin, L) de la tranche
//         sinon k_vtx < bord_vertex_modele : rho_vtx(k_vtx, L) de la tranche
//         sinon                        : rho_interieur(L) de la tranche (0 au-dela de max_lag)
//       rho_fin, rho_vtx, rho_interieur : tous Z, toutes longueurs de la tranche (definitions de l'etape 2) ;
//       ecart C - M sur les paires 1 <= L <= max_lag, compare au bruit statistique (1 - C^2) / racine(N) ;
//       idem sur le corps (paires a au moins n_fin_exclus noeuds de la fin) ;
//     - mesure de la contrainte de charge : a' C a / a' a, a_m = w_m sigma_m sd_m (0 si exacte).
//   Tous profils : sigma_forme.txt (sigma brut selon la position en noeuds, par Z) ; fin_noeuds.txt (valeurs des
//   derniers noeuds, liens avec dL, tail_ratio, tail_sigma, inclinaison, KE/A).
// ---------------------------------------------------------------------------

#include "etude_frag.hpp"
#include "etude_residus.hpp"

#include <map>
#include <string>
#include <vector>

// diagonalisation d'une matrice symetrique n x n (a[i n + j]) par la methode de Jacobi cyclique ;
// valeurs propres decroissantes dans w, vecteurs propres en colonnes de v (v[i n + k] : composante i du vecteur k)
void etude_jacobi(std::vector<double> a, int n, std::vector<double>& w, std::vector<double>& v);

void etude_etape3(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta,
                  const EtudeParams& par, const std::string& dir);
