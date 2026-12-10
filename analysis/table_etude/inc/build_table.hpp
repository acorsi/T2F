#pragma once

// ---------------------------------------------------------------------------
// Tache build_table : tables de profils (un fichier texte par Z, profil_Z<Z>.dat, format 3) construites a partir
// des profils reconstruits par reco_profil, pour les fragments etiquetes (Z, A connus).
//
// Pour chaque fragment retenu :
//   - profil q(s) lineaire entre les noeuds (noeud m en s = m delta), demi-chapeau au vertex, dernier chapeau
//     entier : q s'annule en s = n_nodes delta (voxels de profile_basis jusqu'a M delta), origine de r ;
//   - abscisse x = r / A (cm/u), r = n_nodes delta - s ;
//   - E_app = W x integrale du profil (RecoFile::profile_integral), energie apparente sans PHD ;
//   - ancrage : point ou l'integrale de q dx depuis la fin vaut Q_ref = eps_ref / W (e-/u), calcul exact sur
//     le profil lineaire ; x = 0 a l'ancrage, x > 0 vers le vertex.
// Pour chaque Z : modele de bruit local (table_local.hpp) : profil moyen realigne sur la chute, decalage et
// echelle par profil, bruit local correle entre noeuds ; parametres calibres par bouclage (generation de la meme
// population, meme analyse que sur la reco).
// La verite n'est utilisee que pour Z et A (KE vrai et label_cos ne sont jamais lus).
// ---------------------------------------------------------------------------

#include "reco_file.hpp"

#include <string>

struct BuildTableParams {
    std::string input_file;       // nom du fichier de reco_profil (en-tete des tables)
    std::string output_dir;       // dossier des tables (cree s'il n'existe pas)
    double W_eV;                  // energie moyenne par paire (eV)
    int    Z_min, Z_max;          // Z traites ; 0 = pas de borne
    double eps_ref;               // energie apparente residuelle par nucleon au point d'ancrage (MeV/u)
    int    require_contained;     // 1 = fragments avec not_contained = 0 seulement
    int    n_min;                 // nombre minimal de profils pour ecrire la table d'un Z
    int    n_max_profils;         // plafond par Z, tirage aleatoire ; 0 = tous
    long long n_events;           // evenements traites, pris depuis le debut du fichier ; 0 = tous
    int    one_fragment;          // 1 = un seul fragment par evenement, lourd ou leger tire au hasard ; 0 = les deux
    int    seed;                  // graine des tirages (choix du fragment, plafond, generation de la calibration)
    int    n_skip;                // noeuds retires cote vertex sur chaque profil
    int    n_min_pt;              // nombre minimal de profils en un point pour que ce point soit mesure
    int    n_fit;                 // points utilises pour l'extrapolation cote vertex
    double x_max_fac;             // fin de l'extrapolation = x_max_fac x plus grand depart recale observe
    double noise_level_frac;      // memes parametres que la tache noise_check (cles noise_*)
    double noise_bulk_frac;
    int    noise_max_lag;
    int    noise_n_levels;
    double noise_pad_mm;
    double k_aberrant;            // garde-fou contre les profils aberrants (noise_check.hpp) ; 0 = aucun
    int    calib_iter;            // iterations de calibration par bouclage (0 = mesure seule, sans correction)
    double dkg;                   // distance cathode-grille (cm) : trace atteignant la grille ecartee ; 0 = pas de controle
    int    trace_calib;           // 1 : une ligne par iteration de calibration (bloc vertex), 0 : non
    double vertex_corr_max;       // format 4 : borne des correlations visees du bloc vertex (|c| <= vertex_corr_max < 1)
    std::string commun_file;      // partie commune (commun.dat) : tables au format 4 ; vide : format 3
};

void run_build_table(const RecoFile& rf, const BuildTableParams& par);
