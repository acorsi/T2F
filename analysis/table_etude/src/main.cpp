// ---------------------------------------------------------------------------
// table_profil : exploitation des profils dE/dx reconstruits par reco_profil.
//
//   usage :  ./table_profil table_profil.cfg [cle=valeur ...]
//   les arguments cle=valeur surchargent le fichier (comme ./process de drift)
//
// main lit la configuration, ouvre le fichier de reco_profil et lance les taches demandees.
// Chaque tache est dans sa propre paire .hpp/.cpp (ex. energy_check).
// ---------------------------------------------------------------------------

#include "config_file.hpp"
#include "energy_check.hpp"
#include "build_table.hpp"
#include "complete_tables.hpp"
#include "commun.hpp"
#include "noise_check.hpp"
#include "reco_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// parametres du run, lus dans le .cfg
struct RunParams {
    std::string input_file;
    int n_events, one_fragment, seed;   // communs a toutes les taches

    // taches (1 = executee)
    int do_energy_check;
    int do_build_table;
    int do_noise_check;
    int do_complete_tables;
    int do_build_commun;

    // parametres des taches
    EnergyCheckParams energy;
    BuildTableParams  table;
    NoiseCheckParams  noise;
    CompleteParams    complete;
    CommunParams      commun;
};

// liste d'entiers separes par des virgules ("44, 49,56") ; leve une erreur si un element n'est pas un entier
static std::vector<int> parse_int_list(const std::string& key, const std::string& s)
{
    std::vector<int> out;
    std::string item;
    std::istringstream in(s);
    while (std::getline(in, item, ',')) {
        size_t a = item.find_first_not_of(" \t");
        if (a == std::string::npos) continue;
        size_t b = item.find_last_not_of(" \t");
        const std::string t = item.substr(a, b - a + 1);
        char* end = 0;
        const long v = std::strtol(t.c_str(), &end, 10);
        if (end == t.c_str() || *end != '\0')
            throw std::runtime_error(key + " : '" + t + "' n'est pas un entier");
        out.push_back((int)v);
    }
    return out;
}

// lecture de la configuration ; une cle inconnue ou une cle obligatoire absente est une erreur
static void read_config(ConfigFile& c, RunParams& R)
{
    R.input_file = c.get_string("input_file");

    R.do_energy_check = c.get_int("energy_check", 0);
    R.do_build_table  = c.get_int("build_table", 0);
    R.do_noise_check  = c.get_int("noise_check", 0);
    R.do_complete_tables = c.get_int("complete_tables", 0);
    R.do_build_commun = c.get_int("build_commun", 0);

    const double W_eV = c.get_double("W_eV", 0.0);
    const int n_events     = c.get_int("n_events", 0);
    const int one_fragment = c.get_int("one_fragment", 1);
    const int seed         = c.get_int("seed", 12345);
    R.n_events = n_events;
    R.one_fragment = one_fragment;
    R.seed = seed;
    R.energy.W_eV         = W_eV;
    R.energy.n_events     = n_events;
    R.energy.one_fragment = one_fragment;
    R.energy.seed         = seed;

    // --- build_table ---
    BuildTableParams& T = R.table;
    T.input_file        = R.input_file;
    T.W_eV              = W_eV;
    T.output_dir        = c.get_string("output_dir", "");
    T.Z_min             = c.get_int   ("Z_min", 0);
    T.Z_max             = c.get_int   ("Z_max", 0);
    T.eps_ref           = c.get_double("eps_ref", 0.2);
    T.require_contained = c.get_int   ("require_contained", 1);
    T.n_min             = c.get_int   ("n_min", 20);
    T.n_max_profils     = c.get_int   ("n_max_profils", 0);
    T.n_events          = n_events;
    T.one_fragment      = one_fragment;
    T.seed              = seed;
    T.n_skip            = c.get_int   ("n_skip", 0);
    T.n_min_pt          = c.get_int   ("n_min_pt", 20);
    T.n_fit             = c.get_int   ("n_fit", 10);
    T.x_max_fac         = c.get_double("x_max_fac", 1.2);
    T.dkg               = c.get_double("dkg", 0.0);

    // --- noise_check (selection et ancrage : memes cles que build_table) ---
    NoiseCheckParams& NC = R.noise;
    NC.output_dir = c.get_string("noise_dir", "");
    NC.Zs         = parse_int_list("noise_Z", c.get_string("noise_Z", ""));
    NC.level_frac = c.get_double("noise_level_frac", 0.5);
    NC.bulk_frac  = c.get_double("noise_bulk_frac", 0.5);
    NC.max_lag    = c.get_int   ("noise_max_lag", 15);
    NC.n_levels   = c.get_int   ("noise_n_levels", 10);
    NC.pad_mm     = c.get_double("noise_pad_mm", 5.0);
    NC.k_aberrant = c.get_double("k_aberrant", 5.0);
    T.k_aberrant  = NC.k_aberrant;
    T.noise_level_frac = NC.level_frac;
    T.noise_bulk_frac  = NC.bulk_frac;
    T.noise_max_lag    = NC.max_lag;
    T.noise_n_levels   = NC.n_levels;
    T.noise_pad_mm     = NC.pad_mm;
    T.calib_iter       = c.get_int("calib_iter", 8);
    T.commun_file      = c.get_string("commun_file", "");
    T.vertex_corr_max  = c.get_double("vertex_corr_max", 0.98);
    T.trace_calib      = c.get_int   ("trace_calib", 0);

    // --- build_commun ---
    CommunParams& CM = R.commun;
    CM.table_dir   = c.get_string("commun_table_dir", "");
    CM.output_file = T.commun_file;
    CM.seuil_pad_e = c.get_double("seuil_pad_e", 5000.0);
    CM.pitch_cm    = c.get_double("pad_pitch_cm", 0.515);
    CM.n_incl      = c.get_int   ("commun_n_incl", 12);
    CM.n_psi       = c.get_int   ("commun_n_psi", 9);
    CM.n_motif     = c.get_int   ("commun_n_motif", 6);
    CM.n_quant     = c.get_int   ("commun_n_quant", 21);

    // --- complete_tables ---
    CompleteParams& CP = R.complete;
    CP.input_dir        = c.get_string("complete_input_dir", T.output_dir);
    CP.output_dir       = c.get_string("complete_output_dir", "");
    CP.Z_table_min      = c.get_int   ("Z_table_min", 29);
    CP.Z_table_max      = c.get_int   ("Z_table_max", 70);
    CP.n_bon            = c.get_int   ("n_bon", 100);
    CP.seuil_rms_q      = c.get_double("seuil_rms_q", 0.005);
    CP.seuil_rms_sigma  = c.get_double("seuil_rms_sigma", 0.03);
    CP.seuil_rel_delta  = c.get_double("seuil_rel_delta", 0.25);
    CP.seuil_rel_g      = c.get_double("seuil_rel_g", 0.25);
    CP.seuil_noeuds     = c.get_double("seuil_noeuds", 0.5);
    CP.seuil_gain_delta = c.get_double("seuil_gain_delta", 1.5);
    CP.k_mad            = c.get_double("k_mad", 5.0);
    CP.seuil_forme      = c.get_double("seuil_forme", 0.01);
    CP.k_forme          = c.get_double("k_forme", 3.0);
    CP.seuil_rel_vertex = c.get_double("seuil_rel_vertex", 0.15);
    CP.n_bord           = c.get_int   ("n_bord", 6);
    CP.Z_garder         = parse_int_list("Z_garder", c.get_string("Z_garder", ""));
    CP.Z_remplacer      = parse_int_list("Z_remplacer", c.get_string("Z_remplacer", ""));

    c.check_unused();

    // --- verifications ---
    if (n_events < 0)                         throw std::runtime_error("n_events doit etre >= 0 (0 = tous)");
    if (one_fragment != 0 && one_fragment != 1) throw std::runtime_error("one_fragment doit valoir 0 ou 1");
    if (R.do_energy_check != 0 && R.do_energy_check != 1) throw std::runtime_error("energy_check doit valoir 0 ou 1");
    if (R.do_build_table != 0 && R.do_build_table != 1)   throw std::runtime_error("build_table doit valoir 0 ou 1");
    if (T.trace_calib != 0 && T.trace_calib != 1) throw std::runtime_error("trace_calib doit valoir 0 ou 1");
    if (!(T.vertex_corr_max > 0.0 && T.vertex_corr_max < 1.0))
        throw std::runtime_error("vertex_corr_max doit etre dans ]0, 1[");
    if (R.do_energy_check && !(W_eV > 0.0))
        throw std::runtime_error("energy_check = 1 demande W_eV > 0");
    if (R.do_noise_check != 0 && R.do_noise_check != 1)   throw std::runtime_error("noise_check doit valoir 0 ou 1");
    if (R.do_noise_check) {
        if (!(W_eV > 0.0))                    throw std::runtime_error("noise_check = 1 demande W_eV > 0");
        if (!(T.eps_ref > 0.0))               throw std::runtime_error("eps_ref doit etre > 0 (MeV/u)");
        if (T.n_skip < 0)                     throw std::runtime_error("n_skip doit etre >= 0");
        if (T.dkg < 0.0)                      throw std::runtime_error("dkg doit etre >= 0 (0 = pas de controle)");
        if (T.require_contained != 0 && T.require_contained != 1)
                                              throw std::runtime_error("require_contained doit valoir 0 ou 1");
        if (NC.output_dir.empty())            throw std::runtime_error("noise_check = 1 demande noise_dir");
        if (NC.Zs.empty())                    throw std::runtime_error("noise_check = 1 demande noise_Z (liste de Z)");
        if (!(NC.level_frac > 0.0 && NC.level_frac < 1.0))
                                              throw std::runtime_error("noise_level_frac doit etre dans ]0, 1[");
        if (!(NC.bulk_frac > 0.0 && NC.bulk_frac < 1.0))
                                              throw std::runtime_error("noise_bulk_frac doit etre dans ]0, 1[");
        if (NC.max_lag < 1)                   throw std::runtime_error("noise_max_lag doit etre >= 1");
        if (NC.n_levels < 1)                  throw std::runtime_error("noise_n_levels doit etre >= 1");
        if (!(NC.pad_mm > 0.0))               throw std::runtime_error("noise_pad_mm doit etre > 0");
        if (NC.k_aberrant < 0.0)              throw std::runtime_error("k_aberrant doit etre >= 0 (0 = pas de garde-fou)");
    }
    if (R.do_build_commun != 0 && R.do_build_commun != 1) throw std::runtime_error("build_commun doit valoir 0 ou 1");
    if (R.do_build_commun) {
        if (!(W_eV > 0.0))                    throw std::runtime_error("build_commun = 1 demande W_eV > 0");
        if (CM.table_dir.empty())             throw std::runtime_error("build_commun = 1 demande commun_table_dir");
        if (CM.output_file.empty())           throw std::runtime_error("build_commun = 1 demande commun_file (fichier ecrit)");
        if (!(CM.seuil_pad_e > 0.0))          throw std::runtime_error("seuil_pad_e doit etre > 0");
        if (!(CM.pitch_cm > 0.0))             throw std::runtime_error("pad_pitch_cm doit etre > 0");
        if (CM.n_incl < 2 || CM.n_psi < 2)    throw std::runtime_error("commun_n_incl et commun_n_psi doivent etre >= 2");
        if (CM.n_motif < 1)                   throw std::runtime_error("commun_n_motif doit etre >= 1");
        if (CM.n_quant < 3)                   throw std::runtime_error("commun_n_quant doit etre >= 3");
        if (!(T.eps_ref > 0.0))               throw std::runtime_error("eps_ref doit etre > 0 (MeV/u)");
    }
    if (R.do_complete_tables != 0 && R.do_complete_tables != 1)
                                              throw std::runtime_error("complete_tables doit valoir 0 ou 1");
    if (R.do_complete_tables) {
        if (CP.input_dir.empty())             throw std::runtime_error("complete_tables = 1 demande complete_input_dir (ou output_dir)");
        if (CP.output_dir.empty())            throw std::runtime_error("complete_tables = 1 demande complete_output_dir");
        if (CP.output_dir == CP.input_dir)    throw std::runtime_error("complete_output_dir doit differer du dossier d'entree");
        if (CP.Z_table_min < 1 || CP.Z_table_max < CP.Z_table_min)
                                              throw std::runtime_error("Z_table_min et Z_table_max : 1 <= Z_table_min <= Z_table_max");
        if (CP.n_bon < 0)                     throw std::runtime_error("n_bon doit etre >= 0");
        if (!(CP.k_mad > 0.0))                throw std::runtime_error("k_mad doit etre > 0");
        if (!(CP.k_forme >= 0.0))             throw std::runtime_error("k_forme doit etre >= 0");
        if (!(CP.seuil_rel_vertex > 0.0))     throw std::runtime_error("seuil_rel_vertex doit etre > 0");
        if (CP.n_bord < 2)                    throw std::runtime_error("n_bord doit etre >= 2");
        for (size_t i = 0; i < CP.Z_garder.size(); ++i)
            for (size_t j = 0; j < CP.Z_remplacer.size(); ++j)
                if (CP.Z_garder[i] == CP.Z_remplacer[j])
                                              throw std::runtime_error("un Z ne peut pas etre a la fois dans Z_garder et Z_remplacer");
    }
    if (R.do_build_table) {
        if (!(W_eV > 0.0))                    throw std::runtime_error("build_table = 1 demande W_eV > 0");
        if (T.output_dir.empty())             throw std::runtime_error("build_table = 1 demande output_dir");
        if (!(T.eps_ref > 0.0))               throw std::runtime_error("eps_ref doit etre > 0 (MeV/u)");
        if (T.Z_min < 0 || T.Z_max < 0)       throw std::runtime_error("Z_min et Z_max doivent etre >= 0 (0 = pas de borne)");
        if (T.Z_min > 0 && T.Z_max > 0 && T.Z_min > T.Z_max)
                                              throw std::runtime_error("Z_min doit etre <= Z_max");
        if (T.require_contained != 0 && T.require_contained != 1)
                                              throw std::runtime_error("require_contained doit valoir 0 ou 1");
        if (T.n_min < 2)                      throw std::runtime_error("n_min doit etre >= 2");
        if (T.n_max_profils < 0)              throw std::runtime_error("n_max_profils doit etre >= 0 (0 = tous)");
        if (T.n_max_profils > 0 && T.n_max_profils < T.n_min)
                                              throw std::runtime_error("n_max_profils doit etre 0 ou >= n_min");
        if (T.n_skip < 0)                     throw std::runtime_error("n_skip doit etre >= 0");
        if (T.n_min_pt < 2)                   throw std::runtime_error("n_min_pt doit etre >= 2");
        if (!(NC.level_frac > 0.0 && NC.level_frac < 1.0)) throw std::runtime_error("noise_level_frac doit etre dans ]0, 1[");
        if (!(NC.bulk_frac > 0.0 && NC.bulk_frac < 1.0))   throw std::runtime_error("noise_bulk_frac doit etre dans ]0, 1[");
        if (NC.max_lag < 1)                   throw std::runtime_error("noise_max_lag doit etre >= 1");
        if (NC.n_levels < 1)                  throw std::runtime_error("noise_n_levels doit etre >= 1");
        if (!(NC.pad_mm > 0.0))               throw std::runtime_error("noise_pad_mm doit etre > 0");
        if (NC.k_aberrant < 0.0)              throw std::runtime_error("k_aberrant doit etre >= 0 (0 = pas de garde-fou)");
        if (T.calib_iter < 0)                 throw std::runtime_error("calib_iter doit etre >= 0");
        if (T.n_fit < 2)                      throw std::runtime_error("n_fit doit etre >= 2");
        if (T.x_max_fac < 1.0)                throw std::runtime_error("x_max_fac doit etre >= 1");
        if (T.dkg < 0.0)                      throw std::runtime_error("dkg doit etre >= 0 (0 = pas de controle)");
    }
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage : " << argv[0] << " table_profil.cfg [cle=valeur ...]\n";
        return 1;
    }

    // --- configuration ---
    ConfigFile conf;
    RunParams R;
    try {
        conf.load(argv[1]);
        for (int k = 2; k < argc; ++k) conf.set_override(argv[k]);
        read_config(conf, R);
    } catch (const std::exception& e) {
        std::cerr << "Erreur de configuration : " << e.what() << "\n";
        return 1;
    }

    // --- fichier de reco_profil ---
    RecoFile rf;
    if (!rf.open(R.input_file)) {
        std::cerr << "[table_profil] ERREUR : " << rf.error() << "\n";
        return 1;
    }
    std::printf("[table_profil] %s\n", R.input_file.c_str());
    std::printf("  version    : %s\n", rf.version().c_str());
    std::printf("  source     : %s\n", rf.source().c_str());
    std::printf("  convention : %s\n", rf.convention().c_str());
    std::printf("  delta = %g cm, y_plane = %g cm, %lld evenements, verite : %s\n",
                rf.delta(), rf.y_plane(), rf.n_events(), rf.has_truth() ? "oui" : "non");
    std::printf("  traites : %lld evenements (n_events = %d, 0 = tous) ; one_fragment = %d (%s), seed = %d\n",
                (R.n_events > 0 && R.n_events < rf.n_events()) ? (long long)R.n_events : rf.n_events(), R.n_events,
                R.one_fragment, R.one_fragment ? "un fragment par evenement, lourd ou leger au hasard" : "les deux fragments",
                R.seed);

    // --- taches ---
    if (R.do_energy_check) run_energy_check(rf, R.energy);
    if (R.do_noise_check) {
        try {
            run_noise_check(rf, R.table, R.noise);
        } catch (const std::exception& e) {
            std::cerr << "[noise_check] ERREUR : " << e.what() << "\n";
            return 1;
        }
    }
    if (R.do_build_commun) {
        try {
            run_build_commun(rf, R.table, R.noise, R.commun);
        } catch (const std::exception& e) {
            std::cerr << "[build_commun] ERREUR : " << e.what() << "\n";
            return 1;
        }
    }
    if (R.do_build_table) {
        try {
            run_build_table(rf, R.table);
        } catch (const std::exception& e) {
            std::cerr << "[build_table] ERREUR : " << e.what() << "\n";
            return 1;
        }
    }

    if (R.do_complete_tables) {
        try {
            run_complete_tables(R.complete);
        } catch (const std::exception& e) {
            std::cerr << "[complete_tables] ERREUR : " << e.what() << "\n";
            return 1;
        }
    }

    return 0;
}
