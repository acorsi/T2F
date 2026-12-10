// etude_gardefou.cpp : voir etude_gardefou.hpp
#include "etude_gardefou.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

double mediane(std::vector<double> v)
{
    if (v.empty()) return NaN;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

} // namespace

GardeFou etude_gardefou(std::vector<EtudeFrag>& F, double k, const std::string& dir)
{
    GardeFou G;
    if (!(k > 0.0)) return G;
    // chi2 par profil (NaN : Z non analyse ou aucun noeud defini)
    std::vector<double> chi2(F.size(), NaN), lc;
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.e.empty()) continue;
        double s = 0.0;
        long n = 0;
        for (size_t m = 0; m < f.e.size(); ++m)
            if (f.e[m] == f.e[m]) { s += f.e[m] * f.e[m]; ++n; }
        if (n == 0) continue;
        chi2[i] = s / n;
        if (chi2[i] > 0.0) lc.push_back(std::log(chi2[i]));
    }
    if (lc.size() < 20) return G;
    const double med = mediane(lc);
    std::vector<double> ad(lc.size());
    for (size_t i = 0; i < lc.size(); ++i) ad[i] = std::fabs(lc[i] - med);
    const double sr = 1.4826 * mediane(ad);
    G.seuil_chi2 = std::exp(med + k * sr);
    G.n_teste = (long)lc.size();

    // histogramme de log10 chi2
    {
        const std::string path = dir + "/gardefou_chi2.txt";
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) throw std::runtime_error("impossible d'ecrire " + path);
        std::fprintf(f, "# garde-fou : histogramme de log10(chi2), chi2 = moyenne de e^2 sur les noeuds du profil\n");
        std::fprintf(f, "# seuil_chi2 = %.6g\n# k_aberrant = %g\n# mediane_chi2 = %.6g\n", G.seuil_chi2, k, std::exp(med));
        std::fprintf(f, "# colonnes : log10_chi2_centre  nombre\n");
        const int NB = 120;
        const double lo = -2.0, hi = 4.0, w = (hi - lo) / NB;
        std::vector<long> h(NB, 0);
        for (size_t i = 0; i < lc.size(); ++i) {
            int b = (int)std::floor((lc[i] / std::log(10.0) - lo) / w);
            if (b < 0) b = 0;
            if (b >= NB) b = NB - 1;
            ++h[b];
        }
        for (int b = 0; b < NB; ++b) std::fprintf(f, "%.4f %ld\n", lo + (b + 0.5) * w, h[b]);
        std::fclose(f);
    }

    // liste des profils ecartes, puis retrait
    const std::string path = dir + "/aberrants.txt";
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    std::fprintf(f, "# garde-fou : profils ecartes (chi2 > %.6g ; k_aberrant = %g)\n", G.seuil_chi2, k);
    std::fprintf(f, "# colonnes : evenement  fragment  Z  A  n_noeuds  incl  psi  Q (e-)  keA (MeV/u)  chi2  dL  tail_ratio  tail_sigma\n");
    std::vector<EtudeFrag> garde;
    garde.reserve(F.size());
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& e = F[i];
        if (chi2[i] == chi2[i] && chi2[i] > G.seuil_chi2) {
            std::fprintf(f, "%ld %d %d %d %d %.3f %.3f %.6e %.5f %.5g %.5g %.5g %.5g\n", e.ev, e.k, e.Z, e.A, e.n, e.incl,
                         e.psi, e.Q, e.keA, chi2[i], e.dL, e.tail_ratio, e.tail_sigma);
            ++G.n_ecarte;
            continue;
        }
        garde.push_back(e);
    }
    std::fclose(f);
    F.swap(garde);
    std::printf("[garde-fou] %ld profils testes, %ld ecartes (%.3f %%) ; seuil chi2 = %.4g (mediane %.4g) ; liste : %s\n",
                G.n_teste, G.n_ecarte, 100.0 * G.n_ecarte / G.n_teste, G.seuil_chi2, std::exp(med), path.c_str());
    return G;
}
