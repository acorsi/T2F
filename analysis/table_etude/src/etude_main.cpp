// ---------------------------------------------------------------------------
// etude_residu : etude TEMPORAIRE des residus des profils reconstruits (etat des lieux avant de
// choisir le modele de generation). A supprimer une fois l'etude terminee (fichiers etude_* et
// lignes etude_residu du CMakeLists.txt).
//
//   usage :  ./etude_residu etude_residu.cfg [cle=valeur ...]
// ---------------------------------------------------------------------------

#include "config_file.hpp"
#include "etude_etape1.hpp"
#include "etude_etape2.hpp"
#include "etude_etape3.hpp"
#include "etude_gardefou.hpp"
#include "etude_decalage.hpp"
#include "etude_recomb.hpp"
#include "etude_fin.hpp"
#include "etude_frag.hpp"
#include "etude_residus.hpp"
#include "reco_file.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

// liste de nombres separes par des virgules ("0.1, 0.2,0.4")
static std::vector<double> liste_nombres(const std::string& key, const std::string& s)
{
    std::vector<double> out;
    std::string item;
    std::istringstream in(s);
    while (std::getline(in, item, ',')) {
        const size_t a = item.find_first_not_of(" \t");
        if (a == std::string::npos) continue;
        const size_t b = item.find_last_not_of(" \t");
        const std::string t = item.substr(a, b - a + 1);
        char* end = 0;
        const double v = std::strtod(t.c_str(), &end);
        if (end == t.c_str() || *end != '\0') throw std::runtime_error(key + " : '" + t + "' n'est pas un nombre");
        out.push_back(v);
    }
    return out;
}

// liste de mots separes par des virgules ("fin, total")
static std::vector<std::string> liste_mots(const std::string& s)
{
    std::vector<std::string> out;
    std::string item;
    std::istringstream in(s);
    while (std::getline(in, item, ',')) {
        const size_t a = item.find_first_not_of(" \t");
        if (a == std::string::npos) continue;
        const size_t b = item.find_last_not_of(" \t");
        out.push_back(item.substr(a, b - a + 1));
    }
    return out;
}

static void lire_config(ConfigFile& c, EtudeParams& P)
{
    P.input_file        = c.get_string("input_file");
    P.output_dir        = c.get_string("output_dir");
    P.W_eV              = c.get_double("W_eV", 0.0);
    P.eps_ref           = c.get_double("eps_ref", 0.2);
    P.pad_pitch_cm      = c.get_double("pad_pitch_cm", 0.0);
    P.n_events          = c.get_int("n_events", 0);
    P.one_fragment      = c.get_int("one_fragment", 0);
    P.seed              = c.get_int("seed", 12345);
    P.parite            = c.get_int("parite", 0);
    P.require_contained = c.get_int("require_contained", 1);
    P.exclure_rallonges = c.get_int("exclure_rallonges", 0);
    P.n_incl            = c.get_int("n_incl", 6);
    P.n_min             = c.get_int("n_min", 200);
    P.n_min_pt          = c.get_int("n_min_pt", 50);
    P.max_lag           = c.get_int("max_lag", 20);
    P.mu_sous_pas       = c.get_int("mu_sous_pas", 4);
    P.trace_Z           = c.get_string("trace_Z", "");      // utilise seulement par les scripts de graphes
    // cles lues seulement par les scripts Python (etude_tables.py, etude_trace11.py) : acceptees, ignorees ici
    {
        const char* py[] = {"dedx_dir", "dedx_jeux", "dedx_emin", "dedx_emax", "dedx_degre", "dedx_constantes",
                            "prolongement", "tables_modele", "eps_max_hors"};
        for (size_t k = 0; k < sizeof(py) / sizeof(py[0]); ++k) c.get_string(py[k], "");
    }
    P.etape             = c.get_int("etape", 1);
    P.eps_liste         = liste_nombres("eps_liste", c.get_string("eps_liste", ""));
    P.n_psi             = c.get_int("n_psi", 3);
    P.interieur_fin     = c.get_int("interieur_fin", 12);
    P.interieur_vertex  = c.get_int("interieur_vertex", 6);
    P.n_bord            = c.get_int("n_bord", 25);
    P.ancrages          = liste_mots(c.get_string("ancrages", "fin"));
    P.ancrage_iter      = c.get_int("ancrage_iter", 3);
    P.incl_bornes       = liste_nombres("incl_bornes", c.get_string("incl_bornes", ""));
    P.theta_cible_max   = c.get_double("theta_cible_max", 90.0);
    P.incl_max          = c.get_double("incl_max", 90.0);
    P.k_aberrant        = c.get_double("k_aberrant", 5.0);
    P.n_min_cov         = c.get_int("n_min_cov", 1000);
    P.n_modes           = c.get_int("n_modes", 8);
    P.bord_fin_modele   = c.get_int("bord_fin_modele", 7);
    P.bord_vertex_modele = c.get_int("bord_vertex_modele", 2);
    P.dec_iter          = c.get_int("dec_iter", 3);
    P.n_fit_fin         = c.get_int("n_fit_fin", 10);
    P.s_max_mm          = c.get_double("s_max_mm", 10.0);
    P.n_fin_exclus      = c.get_int("n_fin_exclus", 3);
    P.don_k_min         = c.get_int("don_k_min", 2);
    P.don_k_max         = c.get_int("don_k_max", 4);
    P.don_dz_liste      = liste_nombres("don_dz_liste", c.get_string("don_dz_liste", "2, 4, 6"));
    P.don_min           = c.get_int("don_min", 50);
    P.n_extrap          = c.get_double("n_extrap", 1.5e6);
    P.memo_n            = c.get_int("memo_n", 3000);
    P.cadre_donneur     = c.get_int("cadre_donneur", 0);
    P.fin_rapport       = c.get_int("fin_rapport", 0);
    P.moy_voisins       = c.get_int("moy_voisins", 50);
    P.raccord_fin       = c.get_int("raccord_fin", 0);
    P.raccord_reg       = c.get_double("raccord_reg", 0.05);
    P.raccord_min       = c.get_int("raccord_min", 200);
    P.fin_dz_liste      = liste_nombres("fin_dz_liste", c.get_string("fin_dz_liste", "2, 4, 6"));
    P.fin_n_min         = c.get_int("fin_n_min", 200);
    P.fin_phase         = c.get_double("fin_phase", 0.1);
    P.fin_k_min         = c.get_int("fin_k_min", 20);
    P.fin_n_tirages     = c.get_int("fin_n_tirages", 5);
    P.cible_complete    = c.get_int("cible_complete", 0);
    P.norm_corps        = c.get_int("norm_corps", 0);
    P.taille_delta      = c.get_int("taille_delta", 0);
    P.don_dz_min        = c.get_int("don_dz_min", 0);
    P.raccord_fen       = c.get_int("raccord_fen", 8);
    P.centrage_n        = c.get_int("centrage_n", 0);
    P.corr_dend         = c.get_int("corr_dend", 0);
    P.don_n_ecart       = c.get_int("don_n_ecart", -1);
    P.don_fin_hasard    = c.get_int("don_fin_hasard", 0);
    P.don_n_sens        = c.get_int("don_n_sens", 0);
    P.z_caches          = liste_nombres("z_caches", c.get_string("z_caches", ""));
    P.ingredients_caches = c.get_string("ingredients_caches", "");
    P.prolongement_mu   = c.get_string("prolongement_mu", "");
    P.reserve           = c.get_int("reserve", 0);
    P.reserve_modulo    = c.get_int("reserve_modulo", 10);
    P.reserve_reste     = c.get_int("reserve_reste", 9);
    P.z_hors            = liste_nombres("z_hors", c.get_string("z_hors", ""));
    P.ingredients_hors  = c.get_string("ingredients_hors", "");
    P.extrap_frac       = c.get_double("extrap_frac", 0.8);
    P.extrap_m0         = c.get_int("extrap_m0", 6);
    P.seg_min           = c.get_int("seg_min", 5);
    P.seg_max           = c.get_int("seg_max", 10);
    P.don_voisins       = c.get_int("don_voisins", 50);
    P.don_poids_liste   = liste_mots(c.get_string("don_poids_liste", "copie, signe, absnorm, exp2"));
    c.check_unused();
    if (P.eps_liste.empty()) P.eps_liste.push_back(P.eps_ref);

    if (!(P.W_eV > 0.0))                      throw std::runtime_error("W_eV doit etre > 0 (eV)");
    if (!(P.eps_ref > 0.0))                   throw std::runtime_error("eps_ref doit etre > 0 (MeV/u)");
    if (!(P.pad_pitch_cm > 0.0))              throw std::runtime_error("pad_pitch_cm doit etre > 0 (cm)");
    if (P.n_events < 0)                       throw std::runtime_error("n_events doit etre >= 0 (0 = tous)");
    if (P.one_fragment != 0 && P.one_fragment != 1) throw std::runtime_error("one_fragment doit valoir 0 ou 1");
    if (P.parite < 0 || P.parite > 2)         throw std::runtime_error("parite doit valoir 0, 1 ou 2");
    if (P.require_contained != 0 && P.require_contained != 1)
                                              throw std::runtime_error("require_contained doit valoir 0 ou 1");
    if (P.exclure_rallonges != 0 && P.exclure_rallonges != 1)
                                              throw std::runtime_error("exclure_rallonges doit valoir 0 ou 1");
    if (P.n_incl < 1)                         throw std::runtime_error("n_incl doit etre >= 1");
    if (P.n_min < 2)                          throw std::runtime_error("n_min doit etre >= 2");
    if (P.n_min_pt < 2)                       throw std::runtime_error("n_min_pt doit etre >= 2");
    if (P.max_lag < 1)                        throw std::runtime_error("max_lag doit etre >= 1");
    if (P.mu_sous_pas < 1)                    throw std::runtime_error("mu_sous_pas doit etre >= 1");
    if (P.etape < 1 || P.etape > 11)          throw std::runtime_error("etape doit valoir 1 a 11");
    if (P.reserve < 0 || P.reserve > 2)       throw std::runtime_error("reserve doit valoir 0, 1 ou 2");
    if (P.reserve_modulo < 2 || P.reserve_reste < 0 || P.reserve_reste >= P.reserve_modulo)
                                              throw std::runtime_error("reserve_modulo >= 2 et 0 <= reserve_reste < reserve_modulo");
    if (P.etape == 11) {
        if (P.reserve == 0)                   throw std::runtime_error("etape 11 : reserve = 1 (tables, reserve exclue) ou 2 "
                                                                       "(ecriture de la reserve) requis");
        if (P.prolongement_mu.empty())        throw std::runtime_error("etape 11 (tables) : prolongement_mu requis");
        if (P.z_hors.empty() || P.ingredients_hors.empty())
                                              throw std::runtime_error("etape 11 (tables) : z_hors et ingredients_hors requis");
        if (!P.z_caches.empty())              throw std::runtime_error("etape 11 (tables) : z_caches interdit (utiliser z_hors)");
        if (!P.norm_corps || P.don_n_ecart < 0 || P.corr_dend || P.taille_delta || P.centrage_n || P.cadre_donneur)
            throw std::runtime_error("etape 11 (tables) : methode figee requise : norm_corps = 1, don_n_ecart >= 0, "
                                     "corr_dend = 0, taille_delta = 0, centrage_n = 0, cadre_donneur = 0");
        bool seg = false;
        for (size_t i = 0; i < P.don_poids_liste.size(); ++i) if (P.don_poids_liste[i] == "seg") seg = true;
        if (!seg)                             throw std::runtime_error("etape 11 (tables) : don_poids_liste doit contenir seg");
    }
    if (P.don_k_min < 2 || P.don_k_max < P.don_k_min)
                                              throw std::runtime_error("don_k_min >= 2 et don_k_max >= don_k_min requis");
    if (P.don_dz_liste.empty())               throw std::runtime_error("don_dz_liste : au moins une valeur");
    for (size_t i = 0; i < P.don_dz_liste.size(); ++i) {
        if (P.don_dz_liste[i] < 0.0 || P.don_dz_liste[i] != (int)P.don_dz_liste[i])
                                              throw std::runtime_error("don_dz_liste : entiers >= 0");
        if (i > 0 && P.don_dz_liste[i] <= P.don_dz_liste[i - 1])
                                              throw std::runtime_error("don_dz_liste : valeurs strictement croissantes");
    }
    if (P.don_min < P.don_k_max)              throw std::runtime_error("don_min doit etre >= don_k_max");
    if (P.don_voisins < P.don_k_max)          throw std::runtime_error("don_voisins doit etre >= don_k_max");
    if (P.don_voisins < 1)                    throw std::runtime_error("don_voisins doit etre >= 1");
    if (!(P.n_extrap > 0.0))                  throw std::runtime_error("n_extrap doit etre > 0");
    if (P.memo_n < 0)                         throw std::runtime_error("memo_n doit etre >= 0");
    if (P.cadre_donneur != 0 && P.cadre_donneur != 1)
                                              throw std::runtime_error("cadre_donneur doit valoir 0 ou 1");
    if (P.moy_voisins < P.don_voisins)        throw std::runtime_error("moy_voisins doit etre >= don_voisins");
    if (P.moy_voisins < P.don_k_max + 1)      throw std::runtime_error("moy_voisins doit etre > don_k_max");
    if (P.fin_rapport < 0 || P.fin_rapport > 3)
                                              throw std::runtime_error("fin_rapport doit valoir 0, 1, 2 ou 3");
    if (P.raccord_fin < 0 || P.raccord_fin > 6)
                                              throw std::runtime_error("raccord_fin doit valoir 0 a 6");
    if (P.raccord_reg < 0.0)                  throw std::runtime_error("raccord_reg doit etre >= 0");
    if (P.raccord_min < 20)                   throw std::runtime_error("raccord_min doit etre >= 20");
    if (P.fin_dz_liste.empty())               throw std::runtime_error("fin_dz_liste : au moins une valeur");
    for (size_t i = 0; i < P.fin_dz_liste.size(); ++i) {
        if (P.fin_dz_liste[i] < 0.0 || P.fin_dz_liste[i] != (int)P.fin_dz_liste[i])
                                              throw std::runtime_error("fin_dz_liste : entiers >= 0");
        if (i > 0 && P.fin_dz_liste[i] <= P.fin_dz_liste[i - 1])
                                              throw std::runtime_error("fin_dz_liste : valeurs strictement croissantes");
    }
    if (P.fin_n_min < 20)                     throw std::runtime_error("fin_n_min doit etre >= 20");
    if (!(P.fin_phase > 0.0 && P.fin_phase <= 0.5)) throw std::runtime_error("fin_phase dans ]0, 0.5]");
    if (P.fin_k_min < 1)                      throw std::runtime_error("fin_k_min doit etre >= 1");
    if (P.fin_n_tirages < 1)                  throw std::runtime_error("fin_n_tirages doit etre >= 1");
    if (P.extrap_m0 < 1)                      throw std::runtime_error("extrap_m0 doit etre >= 1");
    if (!(P.extrap_frac > 0.2 && P.extrap_frac < 1.0))
                                              throw std::runtime_error("extrap_frac dans ]0.2, 1[");
    if (P.norm_corps != 0 && P.norm_corps != 1) throw std::runtime_error("norm_corps doit valoir 0 ou 1");
    if (P.don_n_ecart >= 0 && (!P.norm_corps || P.taille_delta != 0 || P.centrage_n))
                                              throw std::runtime_error("don_n_ecart >= 0 demande norm_corps = 1, taille_delta = 0 et centrage_n = 0");
    if (P.don_n_sens < -1 || P.don_n_sens > 1) throw std::runtime_error("don_n_sens doit valoir -1, 0 ou 1");
    if (P.don_n_sens != 0 && P.don_n_ecart < 0) throw std::runtime_error("don_n_sens != 0 demande don_n_ecart >= 0");
    if (P.don_n_ecart < -1)                   throw std::runtime_error("don_n_ecart doit etre >= -1");
    if (P.don_fin_hasard != 0 && P.don_fin_hasard != 1) throw std::runtime_error("don_fin_hasard doit valoir 0 ou 1");
    // prolongement_mu, z_hors, ingredients_hors : lus aux etapes 5 et 11 seulement, ignores sinon (un meme cfg sert a
    // toute la chaine de construction des tables : etape 9 puis etape 11)
    if (!P.z_caches.empty()) {
        if (P.etape != 5)                     throw std::runtime_error("z_caches : etape 5 seulement");
        if (P.ingredients_caches.empty())     throw std::runtime_error("z_caches demande ingredients_caches");
        if (!P.norm_corps || P.don_n_ecart < 0 || P.corr_dend || P.cible_complete || P.taille_delta)
            throw std::runtime_error("z_caches demande norm_corps = 1, don_n_ecart >= 0, corr_dend = 0, "
                                     "cible_complete = 0 et taille_delta = 0");
    }
    if (P.taille_delta != 0 && (!P.norm_corps || P.cible_complete))
                                              throw std::runtime_error("taille_delta != 0 demande norm_corps = 1 et cible_complete = 0");
    if (P.don_dz_min < 0)                     throw std::runtime_error("don_dz_min doit etre >= 0");
    if (P.raccord_fen < 1)                    throw std::runtime_error("raccord_fen doit etre >= 1");
    if (P.cible_complete != 0 && P.cible_complete != 1)
                                              throw std::runtime_error("cible_complete doit valoir 0 ou 1");
    if (P.seg_min < 2)                        throw std::runtime_error("seg_min doit etre >= 2");
    if (P.seg_max < 2 * P.seg_min - 1)        throw std::runtime_error("seg_max doit etre >= 2 seg_min - 1");
    if (P.don_poids_liste.empty())            throw std::runtime_error("don_poids_liste : au moins une variante");
    for (size_t i = 0; i < P.don_poids_liste.size(); ++i) {
        const std::string& v = P.don_poids_liste[i];
        if (v != "copie" && v != "signe" && v != "absnorm" && v != "exp2" && v != "egal2" && v != "egal23" && v != "seg")
            throw std::runtime_error("don_poids_liste : '" + v + "' inconnu (copie, signe, absnorm, exp2, egal2, egal23, seg)");
    }
    if (P.dec_iter < 1)                       throw std::runtime_error("dec_iter doit etre >= 1");
    if (P.n_fin_exclus < 0)                   throw std::runtime_error("n_fin_exclus doit etre >= 0");
    if (P.n_fit_fin < 2)                      throw std::runtime_error("n_fit_fin doit etre >= 2");
    if (!(P.s_max_mm > 0.0))                  throw std::runtime_error("s_max_mm doit etre > 0 (mm)");
    if (!(P.theta_cible_max > 0.0 && P.theta_cible_max <= 90.0))
                                              throw std::runtime_error("theta_cible_max dans ]0, 90] degres");
    if (!(P.incl_max > 0.0 && P.incl_max <= 90.0)) throw std::runtime_error("incl_max dans ]0, 90] degres");
    if (P.k_aberrant < 0.0)                   throw std::runtime_error("k_aberrant doit etre >= 0 (0 = pas de garde-fou)");
    if (P.n_min_cov < 10)                     throw std::runtime_error("n_min_cov doit etre >= 10");
    if (P.n_modes < 1)                        throw std::runtime_error("n_modes doit etre >= 1");
    if (P.bord_fin_modele < 0 || P.bord_vertex_modele < 0)
                                              throw std::runtime_error("bord_fin_modele et bord_vertex_modele doivent etre >= 0");
    if (P.etape >= 3 && P.incl_bornes.size() < 2)
                                              throw std::runtime_error("etapes 3 a 6 : incl_bornes doit donner au moins deux bornes");
    for (size_t i = 0; i < P.eps_liste.size(); ++i)
        if (!(P.eps_liste[i] > 0.0))          throw std::runtime_error("eps_liste : valeurs > 0 (MeV/u)");
    if (P.n_psi < 1)                          throw std::runtime_error("n_psi doit etre >= 1");
    if (P.interieur_fin < 0 || P.interieur_vertex < 0)
                                              throw std::runtime_error("interieur_fin et interieur_vertex doivent etre >= 0");
    if (P.n_bord < 1)                         throw std::runtime_error("n_bord doit etre >= 1");
    if (P.ancrages.empty())                   throw std::runtime_error("ancrages : au moins une valeur (fin, total)");
    for (size_t i = 0; i < P.ancrages.size(); ++i)
        if (P.ancrages[i] != "fin" && P.ancrages[i] != "total")
                                              throw std::runtime_error("ancrages : 'fin' ou 'total', pas '" + P.ancrages[i] + "'");
    if (P.ancrage_iter < 1)                   throw std::runtime_error("ancrage_iter doit etre >= 1");
    if (P.incl_bornes.size() == 1)            throw std::runtime_error("incl_bornes : au moins deux bornes");
    for (size_t i = 1; i < P.incl_bornes.size(); ++i)
        if (!(P.incl_bornes[i] > P.incl_bornes[i - 1]))
                                              throw std::runtime_error("incl_bornes : valeurs strictement croissantes");
}

static void creer_dossier(const std::string& d)
{
    struct stat st;
    if (stat(d.c_str(), &st) == 0) {
        if (!S_ISDIR(st.st_mode)) throw std::runtime_error("output_dir existe mais n'est pas un dossier : " + d);
        return;
    }
    if (mkdir(d.c_str(), 0755) != 0)
        throw std::runtime_error("impossible de creer " + d + " : " + std::strerror(errno));
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage : " << argv[0] << " etude_residu.cfg [cle=valeur ...]\n";
        return 1;
    }
    ConfigFile conf;
    EtudeParams P;
    try {
        conf.load(argv[1]);
        for (int k = 2; k < argc; ++k) conf.set_override(argv[k]);
        lire_config(conf, P);
        creer_dossier(P.output_dir);
        // copie de la configuration avec les resultats
        const std::string path = P.output_dir + "/etude_residu_config.txt";
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) throw std::runtime_error("impossible d'ecrire " + path);
        std::fprintf(f, "%s", conf.text().c_str());
        std::fclose(f);
    } catch (const std::exception& e) {
        std::cerr << "Erreur de configuration : " << e.what() << "\n";
        return 1;
    }

    RecoFile rf;
    if (!rf.open(P.input_file)) {
        std::cerr << "[etude_residu] ERREUR : " << rf.error() << "\n";
        return 1;
    }
    std::printf("[etude_residu] %s : %lld evenements, delta = %g cm, verite : %s\n", P.input_file.c_str(), rf.n_events(),
                rf.delta(), rf.has_truth() ? "oui" : "non");
    if (!rf.has_truth()) {
        std::cerr << "[etude_residu] ERREUR : pas de verite dans le fichier\n";
        return 1;
    }

    try {
        // etape 1 : premier ancrage de la liste, eps_ref, dans output_dir ;
        // etape 2 : ancrage fin : une analyse par valeur de eps_liste (output_dir/fin_eps_<valeur>) ;
        //           ancrage total : une analyse (output_dir/total ; eps_ref ne fixe que l'origine des x) ;
        // etape 3 : ancrage total seulement, dans output_dir/etape3 ;
        // etape 4 : ancrage total puis decalage du front de chute par profil, analyse de l'etape 3 dans output_dir/etape4 ;
        // etape 5 : ancrage total, test de la recombinaison de residus (output_dir/etape5/{reel_pair, genere, reel_impair})
        // etape 6 : ancrage total (pour le garde-fou), diagnostic de la fin de grille (output_dir/etape6)
        // etape 7 : ancrage total, distribution de la position de fin par classe (output_dir/etape7)
        // etape 8 : ancrage total, test du tirage de n (output_dir/etape8)
        // etape 9 : ancrage total, donnees pour l'extrapolation a grand KE/A (output_dir/etape9)
        // etape 11 : ancrage total, reserve exclue : ecriture des tables de generation (output_dir/tables)
        // etape 10 : ancrage total, pentes du residu de fin et du vertex en KE/A et position de fin (output_dir/etape10)
        std::vector<std::string> ancs;
        if (P.etape == 1) ancs.push_back(P.ancrages[0]);
        else if (P.etape == 2) ancs = P.ancrages;
        else ancs.push_back("total");
        for (size_t ia = 0; ia < ancs.size(); ++ia) {
            const std::string anc = ancs[ia];
            const std::vector<double> eps = (P.etape != 2 || anc == "total") ? std::vector<double>(1, P.eps_ref)
                                                                              : P.eps_liste;
            for (size_t ie = 0; ie < eps.size(); ++ie) {
                EtudeParams Pe = P;
                Pe.eps_ref = eps[ie];
                std::string dir = P.output_dir;
                if (P.etape == 2) {
                    dir = P.output_dir + "/total";
                    if (anc == "fin") {
                        char sous[64];
                        std::snprintf(sous, sizeof(sous), "/fin_eps_%g", Pe.eps_ref);
                        dir = P.output_dir + sous;
                    }
                } else if (P.etape == 3) {
                    dir = P.output_dir + "/etape3";
                } else if (P.etape == 4) {
                    dir = P.output_dir + "/etape4";
                } else if (P.etape == 5) {
                    dir = P.output_dir + (P.exclure_rallonges ? "/etape5_sans_rallonges" : "/etape5");
                } else if (P.etape == 6) {
                    dir = P.output_dir + (P.exclure_rallonges ? "/etape6_sans_rallonges" : "/etape6");
                } else if (P.etape == 7) {
                    dir = P.output_dir + (P.exclure_rallonges ? "/etape7_sans_rallonges" : "/etape7");
                } else if (P.etape == 8) {
                    dir = P.output_dir + (P.exclure_rallonges ? "/etape8_sans_rallonges" : "/etape8");
                } else if (P.etape == 9) {
                    dir = P.output_dir + (P.exclure_rallonges ? "/etape9_sans_rallonges" : "/etape9");
                } else if (P.etape == 10) {
                    dir = P.output_dir + (P.exclure_rallonges ? "/etape10_sans_rallonges" : "/etape10");
                } else if (P.etape == 11) {
                    dir = P.output_dir + (P.reserve == 2 ? "/reserve" : "/tables");
                    Pe.z_caches = P.z_hors;                 // Z hors : traites comme les Z caches du test B
                    Pe.ingredients_caches = P.ingredients_hors;
                }
                creer_dossier(dir);
                std::vector<EtudeFrag> F;
                EtudeSelCount c;
                etude_select(rf, Pe, F, c);
                std::printf("[etude_residu] ancrage %s, eps_ref = %g : evenements %ld (parite = %d, n_events = %d) ; "
                            "fragments vus %ld, etiquetes %ld, non contenus ecartes %ld, rallonges ecartes %ld, coupure cible (theta > %g) %ld, "
                            "coupure inclinaison (> %g) %ld, trop courts %ld, ancrage impossible %ld ; retenus %ld "
                            "(one_fragment = %d) ; reserve = %d (indice %% %d == %d) : evenements ecartes %ld\n", anc.c_str(),
                            Pe.eps_ref, c.n_ev, Pe.parite, Pe.n_events, c.n_vus,
                            c.n_etiq, c.n_notc, c.n_ral, Pe.theta_cible_max, c.n_theta, Pe.incl_max, c.n_incl, c.n_court,
                            c.n_ancrage, c.n_garde, Pe.one_fragment, Pe.reserve, Pe.reserve_modulo, Pe.reserve_reste,
                            c.n_reserve);
                std::map<int, ZMoyenne> M;
                etude_residus(F, rf.delta(), Pe, anc, M);
                if (Pe.k_aberrant > 0.0) {
                    // garde-fou, puis profil moyen et residus recalcules sans les profils ecartes
                    etude_gardefou(F, Pe.k_aberrant, dir);
                    // ancrage total : on repart de l'ancrage fin pour ne pas garder le placement fait avec les aberrants
                    if (anc == "total")
                        for (size_t i = 0; i < F.size(); ++i)
                            for (int m = 0; m < F[i].n; ++m) F[i].x[m] = (F[i].n - m) * rf.delta() / F[i].A - F[i].xa;
                    etude_residus(F, rf.delta(), Pe, anc, M);
                }
                if ((P.etape == 5 || P.etape == 11) && !Pe.prolongement_mu.empty()) prolonger_mu(F, M, rf.delta(), Pe);
                if ((P.etape == 5 || P.etape == 11) && !Pe.z_caches.empty()) caches_preparer(F, M, rf.delta(), Pe);
                if (P.etape == 1) etude_etape1(F, M, rf.delta(), Pe);
                else if (P.etape == 2) etude_etape2(F, M, rf.delta(), Pe, dir);
                else if (P.etape == 3) etude_etape3(F, M, rf.delta(), Pe, dir);
                else if (P.etape == 5) etude_recomb(F, M, rf.delta(), Pe, dir);
                else if (P.etape == 6) etude_fin(F, rf.delta(), Pe, dir);
                else if (P.etape == 7) etude_fin7(F, rf.delta(), Pe, dir);
                else if (P.etape == 8) etude_fin8(F, rf.delta(), Pe, dir);
                else if (P.etape == 9) etude_fin9(F, M, rf.delta(), Pe, dir);
                else if (P.etape == 10) etude_fin10(F, M, rf.delta(), Pe, dir);
                else if (P.etape == 11 && P.reserve == 2) etude_reserve(F, Pe, dir);
                else if (P.etape == 11) etude_tables(F, M, rf.delta(), Pe, dir);
                else {
                    etude_decalage(F, M, rf.delta(), Pe, dir);
                    etude_etape3(F, M, rf.delta(), Pe, dir);
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[etude_residu] ERREUR : " << e.what() << "\n";
        return 1;
    }
    return 0;
}
