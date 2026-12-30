// calib_pads : inter-calibration des pads de T2F par le profil moyen des traces de fission.
// Voir README.md
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include "ajustement.hpp"

static std::vector<double> tire_gains(const Config& cfg, const Detecteur& det)
{
    std::vector<double> g(det.x.size(), 1.0);
    if (!cfg.gains_faux) return g;
    std::mt19937 alea(cfg.gain_graine);
    std::normal_distribution<double> normale(0.0, 1.0);
    for (size_t p = 0; p < g.size(); p++) {
        double r = std::sqrt(det.x[p] * det.x[p] + det.y[p] * det.y[p]);
        g[p] = 1 + cfg.gain_sigma * normale(alea) + (det.y[p] > 0 ? 0.5 : -0.5) * cfg.gain_demi_plan
             + cfg.gain_rayon * (r / 10 - 0.5);
        if (g[p] <= 0.2) arret("gain faux trop petit : reduire gain_sigma");
    }
    return g;
}

static FILE* ouvre_sortie(const std::string& nom)
{
    FILE* f = std::fopen(nom.c_str(), "w");
    if (!f) arret("impossible d'ecrire " + nom);
    return f;
}

int main(int argc, char** argv)
{
    if (argc != 2) arret("usage : ./calib_pads ../calib_pads.cfg");
    Config cfg = lire_config(argv[1]);
    Donnees D = lire_donnees(cfg);
    const Detecteur& det = D.det;
    const int np = (int)det.x.size();

    std::vector<double> gain = tire_gains(cfg, det);
    for (size_t i = 0; i < D.q.size(); i++) D.q[i] = (float)(D.q[i] * gain[D.pid[i]]);

    Modele mod(cfg, det);
    Resultat R = ajuste(cfg, mod, D);

    // --- normalisation : moyenne des k = 1 pour les pads calibres ---
    double s = 0;
    int nb = 0;
    for (int p = 0; p < np; p++) if (R.calibre[p]) { s += std::exp(R.par.lnk[p]); nb++; }
    const double moy = s / nb;

    // --- ecart k * gain - 1, a un facteur commun pres (moyenne nulle pour r < 5.5 cm) ---
    std::vector<double> r(np), ecart(np, 0.0);
    double s2 = 0;
    int n2 = 0;
    for (int p = 0; p < np; p++) {
        r[p] = std::sqrt(det.x[p] * det.x[p] + det.y[p] * det.y[p]);
        if (!R.calibre[p]) continue;
        ecart[p] = R.par.lnk[p] + std::log(gain[p]);
        if (r[p] < 5.5) { s2 += ecart[p]; n2++; }
    }
    for (int p = 0; p < np; p++) if (R.calibre[p] && n2 > 0) ecart[p] -= s2 / n2;

    FILE* f = ouvre_sortie(cfg.sortie + "_k.txt");
    std::fprintf(f, "# id x_cm y_cm r_cm traversees calibre k erreur_k_pct gain_faux ecart_pct\n");
    for (int p = 0; p < np; p++)
        std::fprintf(f, "%d %.4f %.4f %.4f %.0f %d %.6f %.4f %.6f %.4f\n", p, det.x[p], det.y[p], r[p], R.coups[p], R.calibre[p],
                     R.calibre[p] ? std::exp(R.par.lnk[p]) / moy : 1.0, 100 * R.err[p], gain[p], 100 * ecart[p]);
    std::fclose(f);

    f = ouvre_sortie(cfg.sortie + "_profils.txt");
    std::fprintf(f, "# l_cm profil_grande_charge profil_petite_charge (e-/cm)\n");
    for (int m = 0; m < mod.K; m++) std::fprintf(f, "%.3f %.1f %.1f\n", m * cfg.pas_noeud, R.par.c[m] / moy, R.par.c[mod.K + m] / moy);
    std::fclose(f);

    f = ouvre_sortie(cfg.sortie + "_inclinaison.txt");
    std::fprintf(f, "# uz correction_pct   (attachement : %.6f par cm)\n", R.par.att);
    for (int u = 0; u < mod.NU; u++) std::fprintf(f, "%.3f %.4f\n", -1 + (u + 0.5) * 2.0 / mod.NU, 100 * (std::exp(R.par.f[u]) - 1));
    std::fclose(f);

    // --- resume ---
    std::printf("\nattachement ajuste : %.5f %% par cm (0 attendu si drift n'en simule pas)\n", 100 * R.par.att);
    if (cfg.gains_faux) {
        const double b[] = {0, 2, 4, 5.5, 6.5, 7.5, 8.5, 10.1};
        std::printf("\nEcart entre k trouve et 1 / gain faux (%%), a un facteur commun pres\n");
        std::printf("  r (cm)      pads  calibres  avant rms   apres moyenne   apres rms   erreur stat. prevue\n");
        for (int i = 0; i < 7; i++) {
            int nt = 0, n = 0;
            double m = 0, v = 0, e = 0, g1 = 0, g2 = 0;
            for (int p = 0; p < np; p++) {
                if (r[p] < b[i] || r[p] >= b[i + 1]) continue;
                nt++;
                if (!R.calibre[p]) continue;
                n++;
                m += ecart[p]; v += ecart[p] * ecart[p]; e += R.err[p] * R.err[p];
                g1 += gain[p]; g2 += gain[p] * gain[p];
            }
            if (n < 2) { std::printf("  %4.1f-%4.1f   %5d   %5d\n", b[i], b[i + 1], nt, n); continue; }
            m /= n; g1 /= n;
            std::printf("  %4.1f-%4.1f   %5d   %5d     %6.3f        %+6.3f         %6.3f        %6.3f\n", b[i], b[i + 1], nt, n,
                        100 * std::sqrt(std::max(0.0, g2 / n - g1 * g1)), 100 * m, 100 * std::sqrt(std::max(0.0, v / n - m * m)),
                        100 * std::sqrt(e / n));
        }
        double h[2] = {0, 0};
        int nh[2] = {0, 0};
        for (int p = 0; p < np; p++) if (R.calibre[p] && r[p] < 5.5) { int k = det.y[p] > 0 ? 0 : 1; h[k] += ecart[p]; nh[k]++; }
        if (nh[0] && nh[1])
            std::printf("\necart restant entre demi-plans (r < 5.5 cm) : %+.3f %%  (injecte : %.3f %%)\n", 100 * (h[0] / nh[0] - h[1] / nh[1]),
                        100 * cfg.gain_demi_plan);
    }
    std::printf("\nsorties : %s_k.txt, _profils.txt, _inclinaison.txt\n", cfg.sortie.c_str());
    return 0;
}
