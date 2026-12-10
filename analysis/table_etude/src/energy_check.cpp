// energy_check.cpp : voir energy_check.hpp
#include "energy_check.hpp"
#include "profiles.hpp"
#include "stats.hpp"

#include <cstdio>
#include <random>
#include <vector>

void run_energy_check(const RecoFile& rf, const EnergyCheckParams& par)
{
    std::printf("\n=== energy_check (W = %g eV) ===\n", par.W_eV);

    long long n_frag = 0, n_lab = 0, n_notc = 0;
    std::vector<double> ratio, dE, dE_rel;
    RecoEvent ev;
    const long long n_ev = events_to_process(rf, par.n_events);
    std::mt19937 rng((unsigned)(par.seed + 31337));   // meme tirage que collect_profiles
    for (long long i = 0; i < n_ev; ++i) {
        rf.get_event(i, ev);
        const int u = (int)(rng() & 1u);
        int k_first, k_last, is_heavy;
        pick_fragment(ev, par.one_fragment, u, k_first, k_last, is_heavy);
        for (int k = k_first; k <= k_last; ++k) {
            const FragProfile& p = ev.frag[k];
            ++n_frag;
            if (p.not_contained) ++n_notc;
            if (p.Z < 0) continue;
            ++n_lab;
            if (p.not_contained || !(p.KE_true > 0.0)) continue;
            double Q = rf.profile_integral(p);           // e-
            double E = Q * par.W_eV * 1.0e-6;            // MeV
            ratio.push_back(Q / p.KE_true);              // e-/MeV
            dE.push_back(E - p.KE_true);
            dE_rel.push_back(100.0 * (E - p.KE_true) / p.KE_true);
        }
    }
    std::printf("  fragments : %lld, etiquetes : %lld, non contenus : %lld\n", n_frag, n_lab, n_notc);
    if (!rf.has_truth()) {
        std::printf("  pas de verite dans le fichier : rien a comparer\n");
        return;
    }
    std::printf("  statistiques sur les fragments etiquetes et contenus (attendu : Q / KE un peu sous %.4g e-/MeV)\n",
                1.0e6 / par.W_eV);
    print_stats("Q / KE_vrai", "e-/MeV", compute_stats(ratio));
    print_stats("E_profil - KE_vrai", "MeV", compute_stats(dE));
    print_stats("(E_profil - KE_vrai)/KE", "%", compute_stats(dE_rel));
}
