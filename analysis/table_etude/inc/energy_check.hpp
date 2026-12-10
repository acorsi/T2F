#pragma once

// ---------------------------------------------------------------------------
// Tache energy_check : bilan d'energie des profils reconstruits, sur les fragments
// etiquetes (verite de simulation) et contenus.
//   Q        = integrale du profil (e-)
//   Q / KE_vrai (e-/MeV)                  attendu un peu sous 1e6 / W(eV) (PHD)
//   E_profil = Q W 1e-6 (MeV) ; E_profil - KE_vrai (MeV) et (E_profil - KE_vrai) / KE_vrai (%)
// Pour chaque grandeur : nombre, mediane, moyenne, ecart-type, sigma robuste.
// Evenements et fragments traites : n_events, one_fragment (memes regles que build_table, profiles.hpp).
// ---------------------------------------------------------------------------

#include "reco_file.hpp"

struct EnergyCheckParams {
    double W_eV;          // energie moyenne par paire (eV)
    long long n_events;   // evenements traites depuis le debut du fichier ; 0 = tous
    int one_fragment;     // 1 = un fragment par evenement, lourd ou leger au hasard (meme tirage que build_table)
    int seed;
};

void run_energy_check(const RecoFile& rf, const EnergyCheckParams& par);
