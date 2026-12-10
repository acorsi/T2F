#pragma once

// ---------------------------------------------------------------------------
// Tache noise_check : diagnostic de la structure des fluctuations des profils reconstruits, pour choisir le modele
// de bruit des tables. Memes profils que build_table (selection et ancrage communs, profiles.hpp).
//
// Pour chaque Z demande :
//   1. profil moyen q_moy(x) et sigma(x) (interpolation lineaire sur la grille de pas delta / A_moy) ;
//   2. decalage delta de chaque profil : moindres carres sur la chute (zone ou le gabarit est entre 10 et 90 % du max
//      cote fin, elargie), d'abord contre q_moy puis contre le gabarit realigne ; balayage +- 2 pads ; relatif a la
//      mediane, en cm/u et en mm (delta x A). Pour information : position x_fin ou le profil franchit le niveau
//      L = level_frac x max(q_moy, x <= 0) ;
//   3. profils realignes (x - delta) : moyenne m_al(x) et sigma_al(x) ;
//   4. echelle g de chaque profil : moindres carres g m_al contre le profil realigne, sur le corps de la trace
//      (m_al >= bulk_frac x max(m_al)) ;
//   5. residu aux noeuds : q_noeud - g m_al(x_noeud - delta) ; sigma du residu par x et par niveau de m_al ;
//      correlation du residu (standardise par son sigma local) entre noeuds distants de 1 a max_lag noeuds, sur le
//      corps de la trace : tous les profils, par tiers de A, par moitie de trace ; et, pour comparaison, la meme
//      correlation sur les ecarts bruts q - q_moy (sans decalage ni echelle).
// Fichiers ecrits dans output_dir, pour chaque Z : noise_Z<Z>_resume.txt, _x.txt, _niveau.txt, _rho.txt,
// _profils.txt (voir l'en-tete de chaque fichier).
// ---------------------------------------------------------------------------

#include "build_table.hpp"
#include "reco_file.hpp"

#include <string>
#include <vector>

struct NoiseCheckParams {
    std::string output_dir;       // dossier des fichiers de diagnostic
    std::vector<int> Zs;          // Z analyses
    double level_frac;            // niveau de la position de fin, en fraction du max de q_moy cote fin (x <= 0)
    double bulk_frac;             // corps de la trace : m_al >= bulk_frac x max(m_al)
    int    max_lag;               // ecart maximal en noeuds pour la correlation
    int    n_levels;              // nombre de tranches de niveau pour sigma du residu
    double pad_mm;                // taille de pad (mm) : fractions de |delta| au-dela d'un demi-pad et d'un pad
    double k_aberrant;            // garde-fou : profil ecarte au-dela de mediane + k_aberrant x ecart robuste ; 0 = aucun
    int    n_vertex_res;          // noeuds cote vertex exclus du residu par x (sigma_res) ; 0 = aucun (format 3) ;
                                  // format 4 : 3 (le vertex a son propre facteur de variance)
    NoiseCheckParams() : level_frac(0.5), bulk_frac(0.5), max_lag(15), n_levels(10), pad_mm(5.0), k_aberrant(5.0),
                         n_vertex_res(0) {}
};

// qualite d'un profil apres l'analyse (ajustement du decalage et de l'echelle)
struct ProfQuality {
    int ok;              // 1 : decalage ajuste (0 : ajustement manque ou minimum au bord du balayage)
    double chi2;         // moyenne de (residu / sigma du residu)^2 sur le corps de la trace
    double delta_mm;     // decalage de la chute (mm), relatif a la mediane
    double g;            // echelle
    double end_mm;       // position de la fin du profil par rapport a la chute realignee (mm)
};

// comptage des profils ecartes par le garde-fou
struct AberrantCount {
    long n_in, n_out, n_chi2, n_delta, n_g, n_fin, n_fit;
    double s_chi2, s_delta, s_g, s_fin;      // seuils appliques
    AberrantCount() : n_in(0), n_out(0), n_chi2(0), n_delta(0), n_g(0), n_fin(0), n_fit(0),
                      s_chi2(0), s_delta(0), s_g(0), s_fin(0) {}
};

// resultat de l'analyse d'un Z, utilise par build_table
struct NoiseSummary {
    long N, N_ok, n_edge;                 // profils, profils avec decalage ajuste, minimum au bord du balayage
    double A_moy, dx;                     // masse moyenne, pas de la grille (cm/u)
    double nodes_moy, tz_moy;             // noeuds par profil, zeros consecutifs en fin de profil (moyennes)
    std::vector<double> xg;               // grille (cm/u), x = 0 a l'ancrage
    std::vector<long> n_al, n_res;        // profils realignes par point ; noeuds de residu par point
    std::vector<double> m_al, s_al;       // moyenne et ecart-type des profils realignes (e-/cm)
    std::vector<double> sres;             // ecart-type du residu aux noeuds, par point (e-/cm)
    double sigma_delta_mm, std_delta_mm;  // decalage : sigma robuste et ecart-type (mm)
    double mean_g, sigma_g;               // echelle : moyenne et sigma robuste
    double corr_dg;                       // correlation decalage (mm) - echelle
    double frac_half_pad, frac_pad;       // fractions de |delta| au-dela d'un demi-pad, d'un pad
    std::vector<double> rho, rho_brut;    // correlation du residu (et des ecarts bruts) a l'ecart k noeuds, rho[0] = 1
    double x_bulk_lo, x_bulk_hi;          // corps de la trace
};

// analyse d'un Z (profils ancres de collect_profiles) ; write_files : fichiers de noise_check dans par.output_dir ;
// out : resume (peut etre nul). Renvoie false si l'analyse n'a pas pu etre faite (message ecrit).
struct Prof;
bool analyse_noise_Z(int Z, const std::vector<Prof>& profs, double delta, const NoiseCheckParams& par,
                     bool write_files, NoiseSummary* out, std::vector<ProfQuality>* qual = 0);

// garde-fou contre les profils aberrants (echecs de la reconstruction) : analyse du Z, puis un profil est ecarte si
//   log chi2 > mediane + k x ecart robuste de log chi2 (pics, forme fausse ; log : chi2 tres dissymetrique) ;
//   |delta_mm - mediane| ou |g - mediane| > k x ecart robuste (chute, amplitude) ;
//   ou si son decalage n'a pas pu etre ajuste.
// La fin de trace (end_mm) n'est pas un critere (rallonge longue = comportement de la reco) : comptee seulement.
// Ecart robuste = 1.4826 x mediane des ecarts absolus a la mediane. profs est remplace par les profils gardes.
// list_dir non vide : liste des profils ecartes dans list_dir/aberrants_Z<Z>.txt. tag : prefixe des messages.
// Sans effet si par.k_aberrant <= 0 ou si l'analyse echoue.
AberrantCount filter_aberrant(int Z, std::vector<Prof>& profs, double delta, const NoiseCheckParams& par,
                              const std::string& list_dir, const char* tag);

// sel : parametres de selection et d'ancrage (W_eV, eps_ref, Z_min, Z_max, require_contained, n_skip, dkg),
// les memes que pour build_table
void run_noise_check(const RecoFile& rf, const BuildTableParams& sel, const NoiseCheckParams& par);
