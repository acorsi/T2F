#pragma once

// ---------------------------------------------------------------------------
// Table de profils, modele de bruit local (tache build_table, format = 3).
//
// Un profil genere aux noeuds m d'un fragment de masse A (noeud m en x_m = r_m / A, repere de la table) :
//     q_m = g q_moy(x_m - delta_mm / (10 A)) + sigma_loc(x_m) b_m ,   b_m = somme_k h_k w_(m-k)
//   - delta_mm, g : un tirage par profil, gaussien correle (delta_sigma_mm, g_moyenne, g_sigma, corr_delta_g) ;
//   - w : un tirage N(0,1) independant par noeud ; h : filtre symetrique (somme h_k^2 = 1) dont l'autocorrelation
//     reproduit la correlation mesuree du bruit local entre noeuds ;
//   - q_moy : moyenne des profils realignes sur la chute ; sigma_loc : ecart-type du bruit local aux noeuds.
// Ces grandeurs viennent de l'analyse de noise_check (analyse_noise_Z).
// ---------------------------------------------------------------------------

#include "build_table.hpp"
#include "commun.hpp"
#include "profiles.hpp"
#include "reco_file.hpp"

#include <vector>

// filtre symetrique h_(-K) .. h_K (2K + 1 valeurs, somme des carres = 1) dont l'autocorrelation approche
// rho[1 .. L] (rho[0] = 1) : racine du spectre 1 + 2 somme_k rho_k cos(2 pi f k), mise a 0 la ou il est negatif.
// rho_h[k], k = 0 .. L : autocorrelation obtenue. Si rho contient un NaN : filtre identite (bruit independant).
void design_filter(const std::vector<double>& rho, int K, std::vector<double>& h, std::vector<double>& rho_h);

// table d'un Z ; renvoie true si le fichier est ecrit. cm non nul : format 4 (partie commune, commun.hpp) ;
// cm nul : format 3
bool build_local_Z(int Z, std::vector<Prof>& profs, const ZCount& cnt, double delta,
                   const RecoFile& rf, const BuildTableParams& par, const CommunModel* cm);
