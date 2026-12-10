// etude_decalage.cpp : voir etude_decalage.hpp
#include "etude_decalage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

bool fini(double v) { return v == v; }

// profil moyen (grille fine) en x : 0 avant la grille (cote fin), NaN apres la zone definie
double mu_at(const ZMoyenne& Mz, double x)
{
    const double t = (x - Mz.xf[0]) / Mz.dxf;
    if (t < 0.0) return 0.0;
    const long g0 = (long)std::floor(t);
    if (g0 + 1 >= (long)Mz.xf.size()) return NaN;
    const double a = Mz.muf[g0], b = Mz.muf[g0 + 1];
    if (!fini(a) || !fini(b)) return NaN;
    return a + (t - (double)g0) * (b - a);
}

// charge du modele mu(x_m - s) sur tous les noeuds (poids delta/2 au noeud 0, delta ensuite)
double charge_modele(const EtudeFrag& f, const ZMoyenne& Mz, double s, double delta)
{
    double q = 0.0;
    for (int m = 0; m < f.n; ++m) {
        const double v = mu_at(Mz, f.x[m] - s);
        if (!fini(v)) return NaN;
        q += (m == 0 ? 0.5 * delta : delta) * v;
    }
    return q;
}

// somme des carres sur la fenetre de fin (n_fit derniers noeuds et point de fin) pour le decalage s
double cout(const EtudeFrag& f, const ZMoyenne& Mz, double s, double delta, int n_fit)
{
    const double Qm = charge_modele(f, Mz, s, delta);
    if (!fini(Qm) || !(Qm > 0.0)) return NaN;
    const double c = f.Q / Qm;
    double sc = 0.0;
    const int m0 = std::max(0, f.n - n_fit);
    for (int m = m0; m < f.n; ++m) {
        const double d = f.q[m] - c * mu_at(Mz, f.x[m] - s);
        sc += d * d;
    }
    const double xfin = f.x[f.n - 1] - delta / f.A;               // point de fin, q = 0
    const double d = c * mu_at(Mz, xfin - s);
    sc += d * d;
    return sc;
}

// decalage qui minimise le cout ; false si aucun cout defini ; au_bord : minimum au bord du balayage
bool ajuster(const EtudeFrag& f, const ZMoyenne& Mz, double delta, const EtudeParams& par, double& s_best,
             bool& au_bord)
{
    const double D = par.s_max_mm / (10.0 * f.A);                  // mm le long de la trace -> cm/u
    const double pas = 0.25 / (10.0 * f.A);
    const int NS = (int)std::floor(2.0 * D / pas + 0.5);
    std::vector<double> C(NS + 1, NaN);
    int kb = -1;
    for (int k = 0; k <= NS; ++k) {
        C[k] = cout(f, Mz, -D + k * pas, delta, par.n_fit_fin);
        if (fini(C[k]) && (kb < 0 || C[k] < C[kb])) kb = k;
    }
    if (kb < 0) return false;
    s_best = -D + kb * pas;
    au_bord = (kb == 0 || kb == NS);
    if (!au_bord && fini(C[kb - 1]) && fini(C[kb + 1])) {
        const double den = C[kb - 1] - 2.0 * C[kb] + C[kb + 1];
        if (den > 0.0) s_best += 0.5 * pas * (C[kb - 1] - C[kb + 1]) / den;
    }
    return true;
}

double centile_trie(const std::vector<double>& v, double p)
{
    if (v.empty()) return NaN;
    const double x = p * (double)(v.size() - 1);
    const size_t i = (size_t)x;
    if (i + 1 >= v.size()) return v.back();
    const double fr = x - (double)i;
    return v[i] * (1.0 - fr) + v[i + 1] * fr;
}

double pearson(const std::vector<double>& a, const std::vector<double>& b)
{
    const size_t n = a.size();
    if (n < 2) return NaN;
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n;
    mb /= n;
    double sab = 0.0, saa = 0.0, sbb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return (saa > 0.0 && sbb > 0.0) ? sab / std::sqrt(saa * sbb) : NaN;
}

// ligne de statistiques : N, mediane, sigma robuste, moyenne, ecart-type de s (mm) ; moyenne et ecart-type de c ;
// correlations de s avec KE/A et avec c
void stats_ligne(FILE* f, const char* tete, const std::vector<double>& s, const std::vector<double>& c,
                 const std::vector<double>& k)
{
    std::vector<double> t(s);
    std::sort(t.begin(), t.end());
    double ms = 0.0, ss = 0.0, mc = 0.0, sc = 0.0;
    for (size_t i = 0; i < s.size(); ++i) { ms += s[i]; mc += c[i]; }
    ms /= s.size();
    mc /= c.size();
    for (size_t i = 0; i < s.size(); ++i) { ss += (s[i] - ms) * (s[i] - ms); sc += (c[i] - mc) * (c[i] - mc); }
    ss = std::sqrt(ss / s.size());
    sc = std::sqrt(sc / c.size());
    std::fprintf(f, "%s %8ld %.4f %.4f %.4f %.4f %.5f %.5f %.4f %.4f\n", tete, (long)s.size(), centile_trie(t, 0.5),
                 0.5 * (centile_trie(t, 0.84) - centile_trie(t, 0.16)), ms, ss, mc, sc, pearson(s, k), pearson(s, c));
}

} // namespace

void etude_decalage(std::vector<EtudeFrag>& F, std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                    const std::string& dir)
{
    for (int it = 0; it < par.dec_iter; ++it) {
        long n_ok = 0, n_bord = 0, n_echec = 0;
        double s2 = 0.0;
        for (size_t i = 0; i < F.size(); ++i) {
            EtudeFrag& f = F[i];
            std::map<int, ZMoyenne>::const_iterator im = M.find(f.Z);
            if (im == M.end()) continue;
            double ds = 0.0;
            bool bord = false;
            if (!ajuster(f, im->second, delta, par, ds, bord)) { ++n_echec; continue; }
            if (bord) ++n_bord;
            const double Qm = charge_modele(f, im->second, ds, delta);
            f.s += ds;
            for (int m = 0; m < f.n; ++m) f.x[m] -= ds;
            f.cnorm = (fini(Qm) && Qm > 0.0) ? f.Q / Qm : 1.0;
            s2 += 10.0 * ds * f.A * 10.0 * ds * f.A;
            ++n_ok;
        }
        etude_residus(F, delta, par, "fixe", M);
        std::printf("[decalage] iteration %d : %ld profils ajustes, %ld au bord du balayage (+- %g mm), %ld echecs ; "
                    "correction rms %.4g mm\n", it, n_ok, n_bord, par.s_max_mm, n_echec,
                    n_ok ? std::sqrt(s2 / n_ok) : 0.0);
    }

    // --- bilan : s en mm le long de la trace (10 s A), c
    const std::vector<double>& ei = par.incl_bornes;
    const int NI = (int)ei.size() - 1;
    std::map<int, std::vector<double> > sz, cz, kz;
    std::vector<std::vector<double> > si(NI > 0 ? NI : 0), ci(NI > 0 ? NI : 0), ki(NI > 0 ? NI : 0);
    std::vector<double> sa, ca, ka;
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (M.find(f.Z) == M.end()) continue;
        const double smm = 10.0 * f.s * f.A;
        sz[f.Z].push_back(smm); cz[f.Z].push_back(f.cnorm); kz[f.Z].push_back(f.keA);
        sa.push_back(smm); ca.push_back(f.cnorm); ka.push_back(f.keA);
        if (NI > 0 && f.incl >= ei[0] && f.incl <= ei[NI]) {
            int ii = 0;
            while (ii < NI - 1 && f.incl >= ei[ii + 1]) ++ii;
            si[ii].push_back(smm); ci[ii].push_back(f.cnorm); ki[ii].push_back(f.keA);
        }
    }
    if (sa.empty()) throw std::runtime_error("etape 4 : aucun profil decale");
    FILE* f = std::fopen((dir + "/decalage.txt").c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + dir + "/decalage.txt");
    std::fprintf(f, "# etude_residu etape 4 : decalage s du front de chute (mm le long de la trace, positif = profil decale\n");
    std::fprintf(f, "#   vers le vertex, c'est-a-dire fin plus proche du vertex que la moyenne) et facteur c (charge)\n");
    std::fprintf(f, "# n_fit_fin = %d ; s_max_mm = %g ; dec_iter = %d\n", par.n_fit_fin, par.s_max_mm, par.dec_iter);
    std::fprintf(f, "# type 0 : tous ; type 1 : par Z (cle = Z) ; type 2 : par tranche d'inclinaison (cle = tranche)\n");
    std::fprintf(f, "# colonnes : type  cle  N  s_mediane  s_sigma_robuste  s_moyenne  s_ecart_type  c_moyenne  c_ecart_type"
                    "  corr_s_keA  corr_s_c\n");
    stats_ligne(f, "0 0", sa, ca, ka);
    for (std::map<int, std::vector<double> >::const_iterator it = sz.begin(); it != sz.end(); ++it) {
        char t[32];
        std::snprintf(t, sizeof(t), "1 %d", it->first);
        stats_ligne(f, t, it->second, cz[it->first], kz[it->first]);
    }
    for (int ii = 0; ii < NI; ++ii) {
        if (si[ii].empty()) continue;
        char t[32];
        std::snprintf(t, sizeof(t), "2 %d", ii);
        stats_ligne(f, t, si[ii], ci[ii], ki[ii]);
    }
    std::fclose(f);

    f = std::fopen((dir + "/decalage_hist.txt").c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + dir + "/decalage_hist.txt");
    std::fprintf(f, "# histogramme de s (mm), tous Z ; colonnes : s_centre  nombre\n");
    const double w = 0.25, lo = -par.s_max_mm - 1.0;
    const int NB = (int)std::ceil(2.0 * (par.s_max_mm + 1.0) / w);
    std::vector<long> h(NB, 0);
    for (size_t i = 0; i < sa.size(); ++i) {
        int b = (int)std::floor((sa[i] - lo) / w);
        if (b < 0) b = 0;
        if (b >= NB) b = NB - 1;
        ++h[b];
    }
    for (int b = 0; b < NB; ++b) std::fprintf(f, "%.3f %ld\n", lo + (b + 0.5) * w, h[b]);
    std::fclose(f);
}
