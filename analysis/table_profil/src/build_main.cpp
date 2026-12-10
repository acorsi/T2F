// ---------------------------------------------------------------------------
// build_tables : construction des tables de generation de profils dE/dx des fragments de fission
//
//   usage :  ./build/build_tables tables.cfg [cle=valeur ...]
//
// Deux etapes (cle etape), lancees l'une apres l'autre par construire_tables.sh :
//   etape = mesures : profils moyens, positions de fin et couverture par Z      -> output_dir/mesures
//   etape = tables  : tables de generation (reserve = 1, reserve exclue)        -> output_dir/generation
//                     ou fragments de la reserve (reserve = 2, validation)      -> output_dir/reserve
// Entre les deux, py/etude_tables.py (modele des pertes d'energie) et py/etude_trace11.py (lois en Z, prolongement du
// profil moyen, Z hors de l'ensemble etiquete) ecrivent leurs fichiers dans output_dir/mesures.
// Le code reprend sans changement les fonctions validees de analysis/table_etude (programme etude_residu, etapes 9
// et 11) ; seules les cles lues ici sont acceptees (toute autre cle est une erreur).
// ---------------------------------------------------------------------------

#include "config_file.hpp"
#include "etude_gardefou.hpp"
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

// liste de nombres separes par des virgules ("0, 30, 45")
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

static void liste_entiers_croissants(const std::string& key, const std::vector<double>& v)
{
    if (v.empty()) throw std::runtime_error(key + " : au moins une valeur");
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] < 0.0 || v[i] != (int)v[i]) throw std::runtime_error(key + " : entiers >= 0");
        if (i > 0 && v[i] <= v[i - 1]) throw std::runtime_error(key + " : valeurs strictement croissantes");
    }
}

// lecture du cfg ; etape : "mesures" ou "tables"
static void lire_config(ConfigFile& c, EtudeParams& P, std::string& etape)
{
    // --- donnees et selection
    P.input_file        = c.get_string("input_file");
    P.output_dir        = c.get_string("output_dir");
    etape               = c.get_string("etape", "");
    P.W_eV              = c.get_double("W_eV", 0.0);
    P.eps_ref           = c.get_double("eps_ref", 0.2);
    P.pad_pitch_cm      = c.get_double("pad_pitch_cm", 0.0);
    P.n_events          = c.get_int("n_events", 0);
    P.one_fragment      = c.get_int("one_fragment", 0);
    P.seed              = c.get_int("seed", 12345);
    P.parite            = c.get_int("parite", 0);
    P.require_contained = c.get_int("require_contained", 1);
    P.exclure_rallonges = c.get_int("exclure_rallonges", 0);
    P.theta_cible_max   = c.get_double("theta_cible_max", 90.0);
    P.incl_max          = c.get_double("incl_max", 90.0);
    P.incl_bornes       = liste_nombres("incl_bornes", c.get_string("incl_bornes", ""));
    P.reserve           = c.get_int("reserve", 0);
    P.reserve_modulo    = c.get_int("reserve_modulo", 10);
    P.reserve_reste     = c.get_int("reserve_reste", 9);
    // --- profils moyens, ancrage, garde-fou
    P.n_min             = c.get_int("n_min", 200);
    P.n_min_pt          = c.get_int("n_min_pt", 50);
    P.mu_sous_pas       = c.get_int("mu_sous_pas", 4);
    P.ancrage_iter      = c.get_int("ancrage_iter", 3);
    P.k_aberrant        = c.get_double("k_aberrant", 5.0);
    P.extrap_frac       = c.get_double("extrap_frac", 0.8);
    // --- profil moyen prolonge et Z hors de l'ensemble etiquete (etape tables)
    P.prolongement_mu   = c.get_string("prolongement_mu", "");
    P.z_hors            = liste_nombres("z_hors", c.get_string("z_hors", ""));
    P.ingredients_hors  = c.get_string("ingredients_hors", "");
    // --- methode de generation (ecrite dans parametres.txt, lue par le generateur)
    P.extrap_m0         = c.get_int("extrap_m0", 6);
    P.seg_min           = c.get_int("seg_min", 5);
    P.seg_max           = c.get_int("seg_max", 10);
    P.raccord_fen       = c.get_int("raccord_fen", 8);
    P.raccord_reg       = c.get_double("raccord_reg", 0.05);
    P.raccord_min       = c.get_int("raccord_min", 200);
    P.don_dz_liste      = liste_nombres("don_dz_liste", c.get_string("don_dz_liste", "2, 4, 6"));
    P.don_min           = c.get_int("don_min", 50);
    P.don_k_max         = c.get_int("don_k_max", 4);
    P.don_voisins       = c.get_int("don_voisins", 50);
    P.moy_voisins       = c.get_int("moy_voisins", 50);
    P.don_n_ecart       = c.get_int("don_n_ecart", 0);
    P.don_n_sens        = c.get_int("don_n_sens", 0);
    P.fin_rapport       = c.get_int("fin_rapport", 0);
    P.fin_dz_liste      = liste_nombres("fin_dz_liste", c.get_string("fin_dz_liste", "2, 4, 6"));
    P.fin_n_min         = c.get_int("fin_n_min", 200);
    P.fin_phase         = c.get_double("fin_phase", 0.1);
    P.fin_k_min         = c.get_int("fin_k_min", 20);
    // --- cles lues seulement par les scripts Python : acceptees, ignorees ici
    {
        const char* py[] = {"dedx_dir", "dedx_jeux", "dedx_emin", "dedx_emax", "dedx_degre", "dedx_constantes",
                            "prolongement", "tables_modele", "eps_max_hors", "prolongement_marge"};
        for (size_t k = 0; k < sizeof(py) / sizeof(py[0]); ++k) c.get_string(py[k], "");
    }
    c.check_unused();

    if (etape != "mesures" && etape != "tables") throw std::runtime_error("etape doit valoir mesures ou tables");
    P.etape = (etape == "mesures") ? 9 : 11;            // numeros des etapes d'origine (etude_residu)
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
    if (!(P.theta_cible_max > 0.0 && P.theta_cible_max <= 90.0))
                                              throw std::runtime_error("theta_cible_max dans ]0, 90] degres");
    if (!(P.incl_max > 0.0 && P.incl_max <= 90.0)) throw std::runtime_error("incl_max dans ]0, 90] degres");
    if (P.incl_bornes.size() < 2)             throw std::runtime_error("incl_bornes : au moins deux bornes");
    for (size_t i = 1; i < P.incl_bornes.size(); ++i)
        if (!(P.incl_bornes[i] > P.incl_bornes[i - 1]))
                                              throw std::runtime_error("incl_bornes : valeurs strictement croissantes");
    if (P.reserve < 1 || P.reserve > 2)       throw std::runtime_error("reserve doit valoir 1 (tables, reserve exclue) "
                                                                       "ou 2 (ecriture de la reserve)");
    if (P.reserve == 2 && etape != "tables")  throw std::runtime_error("reserve = 2 : etape = tables seulement");
    if (P.reserve_modulo < 2 || P.reserve_reste < 0 || P.reserve_reste >= P.reserve_modulo)
                                              throw std::runtime_error("reserve_modulo >= 2 et 0 <= reserve_reste < reserve_modulo");
    if (P.n_min < 2)                          throw std::runtime_error("n_min doit etre >= 2");
    if (P.n_min_pt < 2)                       throw std::runtime_error("n_min_pt doit etre >= 2");
    if (P.mu_sous_pas < 1)                    throw std::runtime_error("mu_sous_pas doit etre >= 1");
    if (P.ancrage_iter < 1)                   throw std::runtime_error("ancrage_iter doit etre >= 1");
    if (P.k_aberrant < 0.0)                   throw std::runtime_error("k_aberrant doit etre >= 0 (0 = pas de garde-fou)");
    if (!(P.extrap_frac > 0.2 && P.extrap_frac < 1.0)) throw std::runtime_error("extrap_frac dans ]0.2, 1[");
    if (etape == "tables" && (P.prolongement_mu.empty() || P.z_hors.empty() || P.ingredients_hors.empty()))
        throw std::runtime_error("etape tables : prolongement_mu, z_hors et ingredients_hors requis");
    if (P.extrap_m0 < 1)                      throw std::runtime_error("extrap_m0 doit etre >= 1");
    if (P.seg_min < 2)                        throw std::runtime_error("seg_min doit etre >= 2");
    if (P.seg_max < 2 * P.seg_min - 1)        throw std::runtime_error("seg_max doit etre >= 2 seg_min - 1");
    if (P.raccord_fen < 1)                    throw std::runtime_error("raccord_fen doit etre >= 1");
    if (P.raccord_reg < 0.0)                  throw std::runtime_error("raccord_reg doit etre >= 0");
    if (P.raccord_min < 20)                   throw std::runtime_error("raccord_min doit etre >= 20");
    liste_entiers_croissants("don_dz_liste", P.don_dz_liste);
    if (P.don_k_max < 2)                      throw std::runtime_error("don_k_max doit etre >= 2");
    if (P.don_min < P.don_k_max)              throw std::runtime_error("don_min doit etre >= don_k_max");
    if (P.don_voisins < P.don_k_max)          throw std::runtime_error("don_voisins doit etre >= don_k_max");
    if (P.moy_voisins < P.don_voisins)        throw std::runtime_error("moy_voisins doit etre >= don_voisins");
    if (P.moy_voisins < P.don_k_max + 1)      throw std::runtime_error("moy_voisins doit etre > don_k_max");
    if (P.don_n_ecart < 0)                    throw std::runtime_error("don_n_ecart doit etre >= 0");
    if (P.don_n_sens < -1 || P.don_n_sens > 1) throw std::runtime_error("don_n_sens doit valoir -1, 0 ou 1");
    if (P.fin_rapport < 0 || P.fin_rapport > 3) throw std::runtime_error("fin_rapport doit valoir 0, 1, 2 ou 3");
    liste_entiers_croissants("fin_dz_liste", P.fin_dz_liste);
    if (P.fin_n_min < 20)                     throw std::runtime_error("fin_n_min doit etre >= 20");
    if (!(P.fin_phase > 0.0 && P.fin_phase <= 0.5)) throw std::runtime_error("fin_phase dans ]0, 0.5]");
    if (P.fin_k_min < 1)                      throw std::runtime_error("fin_k_min doit etre >= 1");
}

static void creer_dossier(const std::string& d)
{
    struct stat st;
    if (stat(d.c_str(), &st) == 0) {
        if (!S_ISDIR(st.st_mode)) throw std::runtime_error("existe mais n'est pas un dossier : " + d);
        return;
    }
    if (mkdir(d.c_str(), 0755) != 0)
        throw std::runtime_error("impossible de creer " + d + " : " + std::strerror(errno));
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage : " << argv[0] << " tables.cfg [cle=valeur ...]\n";
        return 1;
    }
    ConfigFile conf;
    EtudeParams P = EtudeParams();      // valeurs nulles pour les champs non lus ici
    std::string etape;
    try {
        conf.load(argv[1]);
        for (int k = 2; k < argc; ++k) conf.set_override(argv[k]);
        lire_config(conf, P, etape);
        creer_dossier(P.output_dir);
        const std::string path = P.output_dir + "/build_tables_config_" + etape + ".txt";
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
        std::cerr << "[build_tables] ERREUR : " << rf.error() << "\n";
        return 1;
    }
    std::printf("[build_tables] %s : %lld evenements, delta = %g cm, verite : %s\n", P.input_file.c_str(), rf.n_events(),
                rf.delta(), rf.has_truth() ? "oui" : "non");
    if (!rf.has_truth()) {
        std::cerr << "[build_tables] ERREUR : pas de verite dans le fichier\n";
        return 1;
    }

    try {
        std::string dir;
        EtudeParams Pe = P;
        if (etape == "mesures") dir = P.output_dir + "/mesures";
        else {
            dir = P.output_dir + (P.reserve == 2 ? "/reserve" : "/generation");
            Pe.z_caches = P.z_hors;                         // Z hors : profil moyen extrapole, ni donneurs ni stats
            Pe.ingredients_caches = P.ingredients_hors;
        }
        creer_dossier(dir);
        // selection (reserve exclue ou seule gardee), ancrage total
        std::vector<EtudeFrag> F;
        EtudeSelCount c;
        etude_select(rf, Pe, F, c);
        std::printf("[build_tables] ancrage total, eps_ref = %g : evenements %ld (n_events = %d) ; fragments vus %ld, "
                    "etiquetes %ld, non contenus ecartes %ld, rallonges ecartes %ld, coupure cible (theta > %g) %ld, "
                    "coupure inclinaison (> %g) %ld, trop courts %ld, ancrage impossible %ld ; retenus %ld "
                    "(one_fragment = %d) ; reserve = %d (indice %% %d == %d) : evenements ecartes %ld\n",
                    Pe.eps_ref, c.n_ev, Pe.n_events, c.n_vus, c.n_etiq, c.n_notc, c.n_ral, Pe.theta_cible_max, c.n_theta,
                    Pe.incl_max, c.n_incl, c.n_court, c.n_ancrage, c.n_garde, Pe.one_fragment, Pe.reserve,
                    Pe.reserve_modulo, Pe.reserve_reste, c.n_reserve);
        // profils moyens et residus ; garde-fou, puis profils moyens et residus sans les profils ecartes
        std::map<int, ZMoyenne> M;
        etude_residus(F, rf.delta(), Pe, "total", M);
        if (Pe.k_aberrant > 0.0) {
            etude_gardefou(F, Pe.k_aberrant, dir);
            for (size_t i = 0; i < F.size(); ++i)          // on repart de l'ancrage fin (sans les aberrants)
                for (int m = 0; m < F[i].n; ++m) F[i].x[m] = (F[i].n - m) * rf.delta() / F[i].A - F[i].xa;
            etude_residus(F, rf.delta(), Pe, "total", M);
        }
        if (etape == "mesures") {
            etude_fin9(F, M, rf.delta(), Pe, dir);
        } else {
            prolonger_mu(F, M, rf.delta(), Pe);
            caches_preparer(F, M, rf.delta(), Pe);
            if (P.reserve == 2) etude_reserve(F, Pe, dir);
            else etude_tables(F, M, rf.delta(), Pe, dir);
        }
    } catch (const std::exception& e) {
        std::cerr << "[build_tables] ERREUR : " << e.what() << "\n";
        return 1;
    }
    return 0;
}
