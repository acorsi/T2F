#ifndef CONFIG_HPP
#define CONFIG_HPP
#include <string>

// Parametres lus dans le fichier .cfg (cle = valeur, # : commentaire)
struct Config {
    std::string drift_prefixe, reco_fichier, sortie;
    int drift_premier, drift_dernier, n_max;
    int gains_faux, gain_graine;
    double gain_sigma, gain_demi_plan, gain_rayon;
    double chi2_max, theta_max, incl_max;
    double charge_min, pas_trace, pas_noeud, l_max;
    int n_inclinaison, ajuste_inclinaison, ajuste_attachement;
    double prior_k, lissage, erreur_max;
    int n_passes, traversees_min, n_threads;
};

void arret(const std::string& message);          // affiche le message et quitte
Config lire_config(const std::string& fichier);
#endif
