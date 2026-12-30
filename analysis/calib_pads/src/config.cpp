#include "config.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>

void arret(const std::string& message)
{
    std::cerr << "[calib_pads] ERREUR : " << message << std::endl;
    std::exit(1);
}

static std::string enleve_blancs(const std::string& s)
{
    size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r");
    return s.substr(a, b - a + 1);
}

// Prend une cle dans la table et l'en retire (ce qui reste a la fin est inconnu)
static std::string prend(std::map<std::string, std::string>& t, const std::string& cle)
{
    if (t.count(cle) == 0) arret("cle manquante dans le .cfg : " + cle);
    std::string v = t[cle];
    t.erase(cle);
    if (v.empty()) arret("cle sans valeur : " + cle);
    return v;
}

static double prend_d(std::map<std::string, std::string>& t, const std::string& cle)
{
    std::string v = prend(t, cle);
    char* fin = 0;
    double x = std::strtod(v.c_str(), &fin);
    if (*fin != '\0') arret("valeur non numerique pour " + cle + " : " + v);
    return x;
}

static int prend_i(std::map<std::string, std::string>& t, const std::string& cle)
{
    double x = prend_d(t, cle);
    if (x != (double)(int)x) arret("valeur entiere attendue pour " + cle);
    return (int)x;
}

Config lire_config(const std::string& fichier)
{
    std::ifstream in(fichier.c_str());
    if (!in) arret("fichier de configuration introuvable : " + fichier);
    std::map<std::string, std::string> t;
    std::string ligne;
    while (std::getline(in, ligne)) {
        size_t d = ligne.find('#');
        if (d != std::string::npos) ligne = ligne.substr(0, d);
        ligne = enleve_blancs(ligne);
        if (ligne.empty()) continue;
        size_t e = ligne.find('=');
        if (e == std::string::npos) arret("ligne sans '=' : " + ligne);
        std::string cle = enleve_blancs(ligne.substr(0, e));
        if (t.count(cle)) arret("cle donnee deux fois : " + cle);
        t[cle] = enleve_blancs(ligne.substr(e + 1));
    }
    Config c;
    c.drift_prefixe = prend(t, "drift_prefixe");
    c.drift_premier = prend_i(t, "drift_premier");
    c.drift_dernier = prend_i(t, "drift_dernier");
    c.reco_fichier = prend(t, "reco_fichier");
    c.sortie = prend(t, "sortie");
    c.n_max = prend_i(t, "n_max");
    c.gains_faux = prend_i(t, "gains_faux");
    c.gain_sigma = prend_d(t, "gain_sigma");
    c.gain_demi_plan = prend_d(t, "gain_demi_plan");
    c.gain_rayon = prend_d(t, "gain_rayon");
    c.gain_graine = prend_i(t, "gain_graine");
    c.chi2_max = prend_d(t, "chi2_max");
    c.theta_max = prend_d(t, "theta_max");
    c.incl_max = prend_d(t, "incl_max");
    c.charge_min = prend_d(t, "charge_min");
    c.pas_trace = prend_d(t, "pas_trace");
    c.pas_noeud = prend_d(t, "pas_noeud");
    c.l_max = prend_d(t, "l_max");
    c.n_inclinaison = prend_i(t, "n_inclinaison");
    c.ajuste_inclinaison = prend_i(t, "ajuste_inclinaison");
    c.ajuste_attachement = prend_i(t, "ajuste_attachement");
    c.prior_k = prend_d(t, "prior_k");
    c.lissage = prend_d(t, "lissage");
    c.erreur_max = prend_d(t, "erreur_max");
    c.n_passes = prend_i(t, "n_passes");
    c.traversees_min = prend_i(t, "traversees_min");
    c.n_threads = prend_i(t, "n_threads");
    if (!t.empty()) arret("cle inconnue dans le .cfg : " + t.begin()->first);
    if (c.pas_trace <= 0 || c.pas_noeud <= 0 || c.l_max <= c.pas_noeud) arret("pas_trace, pas_noeud ou l_max invalide");
    if (c.n_inclinaison < 1 || c.n_passes < 2 || c.n_threads < 1) arret("n_inclinaison >= 1, n_passes >= 2, n_threads >= 1");
    if (c.prior_k <= 0 || c.lissage <= 0 || c.erreur_max <= 0) arret("prior_k, lissage et erreur_max doivent etre > 0");
    if (c.drift_dernier < c.drift_premier) arret("drift_dernier < drift_premier");
    return c;
}
