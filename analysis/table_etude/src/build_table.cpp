// build_table.cpp : voir build_table.hpp
#include "build_table.hpp"
#include "commun.hpp"
#include "profiles.hpp"
#include "table_local.hpp"

#include <cstdio>
#include <map>
#include <vector>

void run_build_table(const RecoFile& rf, const BuildTableParams& par)
{
    const double delta = rf.delta();
    const double Q_ref = par.eps_ref * 1.0e6 / par.W_eV;      // e-/u
    std::printf("\n=== build_table ===\n");
    std::printf("  W = %g eV, eps_ref = %g MeV/u -> Q_ref = %.6g e-/u ; delta = %g cm\n", par.W_eV, par.eps_ref, Q_ref, delta);
    std::printf("  n_min = %d, n_min_pt = %d, n_fit = %d, x_max_fac = %g, n_skip = %d, calib_iter = %d\n",
                par.n_min, par.n_min_pt, par.n_fit, par.x_max_fac, par.n_skip, par.calib_iter);
    std::printf("  noise_level_frac = %g, noise_bulk_frac = %g, noise_max_lag = %d, noise_pad_mm = %g\n",
                par.noise_level_frac, par.noise_bulk_frac, par.noise_max_lag, par.noise_pad_mm);
    std::printf("  require_contained = %d, n_max_profils = %d (0 = tous), dkg = %g cm (0 = pas de controle)\n",
                par.require_contained, par.n_max_profils, par.dkg);
    if (!rf.has_truth()) {
        std::printf("  pas de verite dans le fichier : aucun fragment etiquete, rien a faire\n");
        return;
    }
    make_dir(par.output_dir);
    CommunModel cm;
    if (!par.commun_file.empty()) {
        read_commun(par.commun_file, cm);
        std::printf("  partie commune : %s (format 4)\n", par.commun_file.c_str());
    } else {
        std::printf("  pas de partie commune (commun_file vide) : format 3\n");
    }

    std::map<int, std::vector<Prof> > byZ;
    std::map<int, ZCount> cnt;
    SelectionStats st;
    collect_profiles(rf, par, std::vector<int>(), byZ, cnt, st);
    std::printf("  evenements : %ld, fragments examines : %ld (lourds %ld, legers %ld), etiquetes : %ld, non contenus ecartes : %ld\n",
                st.n_ev, st.n_frag, st.n_H, st.n_L, st.n_lab, st.n_notc);

    int n_written = 0;
    for (std::map<int, ZCount>::const_iterator it = cnt.begin(); it != cnt.end(); ++it) {
        const int Z = it->first;
        if (build_local_Z(Z, byZ[Z], it->second, delta, rf, par, cm.loaded ? &cm : 0)) ++n_written;
    }
    std::printf("[build_table] %d table(s) ecrite(s) dans %s\n", n_written, par.output_dir.c_str());
}
