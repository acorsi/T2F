#pragma once

// ---------------------------------------------------------------------------
// Tache complete_tables : post-traitement des tables (format 3) ecrites par build_table.
//
// 1. Diagnostic de chaque Z present (fichier diagnostic.txt dans le dossier de sortie) :
//    a) trop peu de profils : n_profils < n_bon ;
//    b) calibration non fermee : calibration impossible, fermeture de q_moy > seuil_rms_q, de sigma_loc
//       > seuil_rms_sigma, ecart genere / reco > seuil_rel_delta sur delta ou > seuil_rel_g sur g, ecart de plus de
//       seuil_noeuds noeuds par profil, gain de delta > seuil_gain_delta ;
//    c) incoherence avec les autres Z : pour sigma_loc / q_moy (corps de la trace), rho1 .. rho4, delta et g mesures
//       sur la reco, ajustement d'un polynome de degre 2 en Z (pondere par n_profils) sur les Z qui passent a et b ;
//       un Z dont le residu depasse k_mad x (1.4826 x mediane des |residus|) x max(1, racine(N_median / N)) est
//       signale (tolerance elargie pour les Z peu peuples). Forme : q_moy compare a
//       la prediction de ses voisins par homothetie ; ecart rms dans la zone mesuree / max(q_moy) au-dela de
//       racine(seuil_forme^2 + (k_forme x bruit statistique attendu)^2) ; le bruit attendu vient de sigma_loc, g_sigma,
//       du decalage et du nombre de profils de Z et de ses voisins (iteratif : le Z le plus ecarte est signale, puis les formes sont recalculees sans lui).
//    Z_garder / Z_remplacer imposent la decision.
// 2. Tables de sortie pour tous les Z de [Z_table_min, Z_table_max] :
//    - Z garde : copie de la table, avec la ligne "origine = mesure" ;
//    - Z remplace ou absent : table synthetisee (origine = synthese) par homothetie qui conserve l'energie :
//        q_Z(x) = q_v(x / s) / s ,  sigma_Z(x) = sigma_v(x / s) / s ,  x_fin_Z = s x_fin_v ,
//      avec s = alpha(Z) / alpha(v) ; sigma_Z est en plus multiplie par le rapport de la tendance de sigma/q en Z
//      (cible / voisin : degre 2 sur les Z gardes a l'interieur, droite sur les n_bord Z du bord au-dela) ; alpha est obtenu en enchainant les facteurs ajustes entre Z gardes voisins
//      (s qui superpose au mieux les q_moy) ; log alpha est interpole lineairement en log Z entre Z gardes, et
//      extrapole au-dela par une droite en log Z (loi de puissance) ajustee sur les n_bord Z gardes les plus proches. Entre deux Z gardes : moyenne des
//      deux voisins transformes, ponderes par la proximite en Z ; au-dela des Z gardes : le plus proche.
//      A_moy, KEsurA_min, KEsurA_max : interpolation en Z, extrapolation par une droite ; delta_sigma_mm, g_sigma,
//      g_moyenne, corr_delta_g (trop bruites pour une droite) : interpolation en Z, valeur du Z garde le plus proche
//      au-dela ; rho : moyenne ponderee des voisins, puis meme filtre que build_table. Le debut du support de q_moy
//      est la moyenne ponderee des debuts des voisins transformes.
// ---------------------------------------------------------------------------

#include <string>
#include <vector>

struct CompleteParams {
    std::string input_dir;        // tables de build_table
    std::string output_dir;       // tables completees et diagnostic.txt
    int    Z_table_min, Z_table_max;
    int    n_bon;
    double seuil_rms_q, seuil_rms_sigma;
    double seuil_rel_delta, seuil_rel_g;
    double seuil_noeuds;
    double seuil_gain_delta;
    double k_mad;
    double seuil_forme;           // plancher du seuil de forme (fraction de max(q_moy))
    double k_forme;               // seuil de forme = racine(seuil_forme^2 + (k_forme x bruit statistique attendu)^2)
    double seuil_rel_vertex;      // format 4 : ecart relatif genere / reco maximal des dispersions du vertex
    int    n_bord;                // Z gardes utilises pour l'extrapolation au-dela des Z gardes
    std::vector<int> Z_garder, Z_remplacer;
};

void run_complete_tables(const CompleteParams& par);
