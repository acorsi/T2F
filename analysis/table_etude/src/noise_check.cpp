// noise_check.cpp : voir noise_check.hpp
#include "noise_check.hpp"
#include "profiles.hpp"
#include "stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// grille commune et valeurs des profils (interpolation lineaire), profils decales de shift[r] en x
// (x' = x - shift[r]) ; cote fin de trace, au-dela du profil : q = 0 (couvert) ; cote vertex : non couvert.
// Seuls les profils avec use[r] = 1 sont pris. Sorties : n, moyenne, ecart-type par point.
void grid_stats(const std::vector<Prof>& profs, const std::vector<double>& shift, const std::vector<char>& use,
                const std::vector<double>& xg, std::vector<long>& n, std::vector<double>& m, std::vector<double>& s)
{
    const size_t G = xg.size();
    std::vector<double> s1(G, 0.0), s2(G, 0.0);
    n.assign(G, 0);
    for (size_t r = 0; r < profs.size(); ++r) {
        if (!use[r]) continue;
        const std::vector<double>& x = profs[r].x;
        const std::vector<double>& q = profs[r].q;
        const double sh = shift[r];
        size_t i = 0;
        for (size_t g = 0; g < G; ++g) {
            const double X = xg[g] + sh;                 // abscisse dans le repere du profil
            double val;
            if (X < x.front()) {
                val = 0.0;
            } else {
                if (X > x.back()) break;
                while (i + 2 < x.size() && x[i + 1] < X) ++i;
                const double h = x[i + 1] - x[i];
                double f = (h > 0.0) ? (X - x[i]) / h : 0.0;
                if (f < 0.0) f = 0.0;
                if (f > 1.0) f = 1.0;
                val = q[i] + f * (q[i + 1] - q[i]);
            }
            s1[g] += val;
            s2[g] += val * val;
            ++n[g];
        }
    }
    m.assign(G, 0.0);
    s.assign(G, 0.0);
    for (size_t g = 0; g < G; ++g) {
        if (n[g] == 0) continue;
        m[g] = s1[g] / (double)n[g];
        const double v = (n[g] > 1) ? (s2[g] - s1[g] * s1[g] / (double)n[g]) / (double)(n[g] - 1) : 0.0;
        s[g] = (v > 0.0) ? std::sqrt(v) : 0.0;
    }
}

// premier franchissement du niveau L en partant de la fin (x croissant) ; false si jamais atteint
bool crossing(const std::vector<double>& x, const std::vector<double>& q, double L, double& xc)
{
    for (size_t j = 1; j < x.size(); ++j) {
        if (q[j] >= L) {
            const double dq = q[j] - q[j - 1];
            const double f = (dq > 0.0) ? (L - q[j - 1]) / dq : 0.0;
            xc = x[j - 1] + f * (x[j] - x[j - 1]);
            return true;
        }
    }
    return false;
}

// somme des carres q_j - tpl(x_j - d) sur les noeuds idx
double sq_dev(const std::vector<double>& x, const std::vector<double>& q, const std::vector<double>& xg,
              const std::vector<double>& tpl, size_t G, const std::vector<size_t>& idx, double d)
{
    double f = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        const double e = q[idx[i]] - interp_at(xg, tpl, G, x[idx[i]] - d);
        f += e * e;
    }
    return f;
}

// decalage d du profil (x, q) qui minimise somme (q_j - tpl(x_j - d))^2 sur les noeuds j >= 1 dont l'abscisse est
// dans [w_lo, w_hi] ; tpl est le gabarit sur la grille xg (G points). Balayage de d dans [-D, D] (n_scan pas) puis
// raffinement parabolique. Renvoie false s'il y a moins de 3 noeuds dans la fenetre ; at_edge = minimum au bord.
bool fit_shift(const std::vector<double>& x, const std::vector<double>& q, const std::vector<double>& xg,
               const std::vector<double>& tpl, size_t G, double w_lo, double w_hi, double D, int n_scan,
               double& d_best, bool& at_edge)
{
    std::vector<size_t> idx;
    for (size_t j = 1; j < x.size(); ++j)
        if (x[j] >= w_lo && x[j] <= w_hi) idx.push_back(j);
    if (idx.size() < 3) return false;
    const double step = 2.0 * D / n_scan;
    // F[k] calcule a la demande (valeur < 0 : pas encore calcule)
    std::vector<double> F(n_scan + 1, -1.0);
    // balayage en deux temps : grossier (un pas sur cf), puis fin autour du minimum grossier ; la fenetre fine est
    // elargie tant que le minimum tombe sur son bord. Le minimum fin et le raffinement sont ceux du balayage complet
    // tant que le minimum global est dans la zone exploree (fonction lisse a l'echelle du pas grossier).
    const int cf = 10;
    int kbest = -1;
    for (int k = 0; k <= n_scan; k += cf) {
        F[k] = sq_dev(x, q, xg, tpl, G, idx, -D + k * step);
        if (kbest < 0 || F[k] < F[kbest]) kbest = k;
    }
    if (n_scan % cf != 0) {
        F[n_scan] = sq_dev(x, q, xg, tpl, G, idx, D);
        if (F[n_scan] < F[kbest]) kbest = n_scan;
    }
    int lo = kbest - 2 * cf, hi = kbest + 2 * cf;
    for (;;) {
        if (lo < 0) lo = 0;
        if (hi > n_scan) hi = n_scan;
        for (int k = lo; k <= hi; ++k) {
            if (F[k] < 0.0) F[k] = sq_dev(x, q, xg, tpl, G, idx, -D + k * step);
            if (F[k] < F[kbest]) kbest = k;
        }
        if (kbest == lo && lo > 0) { lo -= 2 * cf; continue; }
        if (kbest == hi && hi < n_scan) { hi += 2 * cf; continue; }
        break;
    }
    at_edge = (kbest == 0 || kbest == n_scan);
    d_best = -D + kbest * step;
    if (!at_edge) {
        const double f0 = F[kbest - 1], f1 = F[kbest], f2 = F[kbest + 1];
        const double den = f0 - 2.0 * f1 + f2;
        if (den > 0.0) d_best += 0.5 * step * (f0 - f2) / den;
    }
    return true;
}

// accumulateur de correlation entre deux series
struct Corr {
    double ab, aa, bb;
    long n;
    Corr() : ab(0.0), aa(0.0), bb(0.0), n(0) {}
    void add(double a, double b) { ab += a * b; aa += a * a; bb += b * b; ++n; }
    double rho() const { return (aa > 0.0 && bb > 0.0) ? ab / std::sqrt(aa * bb) : std::numeric_limits<double>::quiet_NaN(); }
};

double pearson(const std::vector<double>& a, const std::vector<double>& b)
{
    const size_t n = a.size();
    if (n < 2) return std::numeric_limits<double>::quiet_NaN();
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
    return (saa > 0.0 && sbb > 0.0) ? sab / std::sqrt(saa * sbb) : std::numeric_limits<double>::quiet_NaN();
}

FILE* open_out(const std::string& dir, int Z, const char* suffix)
{
    char path[2048];
    std::snprintf(path, sizeof(path), "%s/noise_Z%d_%s.txt", dir.c_str(), Z, suffix);
    FILE* f = std::fopen(path, "w");
    if (!f) throw std::runtime_error(std::string("impossible d'ecrire ") + path);
    return f;
}

// ---------------------------------------------------------------------------
bool check_Z(int Z, const std::vector<Prof>& profs, double delta, const NoiseCheckParams& par,
             bool write_files, NoiseSummary* out, std::vector<ProfQuality>* qual)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const size_t N = profs.size();
    if (N < 20) {
        std::printf("[noise_check] Z = %2d : %ld profil(s), moins de 20 : pas d'analyse\n", Z, (long)N);
        return false;
    }

    // ------------------------------------------------------------ grille (comme build_table)
    double A_sum = 0.0, xmin = 1.0e300, xmax = -1.0e300;
    for (size_t r = 0; r < N; ++r) {
        A_sum += profs[r].A;
        if (profs[r].x.front() < xmin) xmin = profs[r].x.front();
        if (profs[r].x.back() > xmax) xmax = profs[r].x.back();
    }
    const double A_moy = A_sum / (double)N;
    const double dx = delta / A_moy;
    // longueur des profils : noeuds par profil, zeros en fin de profil (noeuds nuls avant la fin, cote fin de trace)
    double nodes_sum = 0.0, tz_sum = 0.0;
    long n_end0 = 0;
    for (size_t r = 0; r < N; ++r) {
        nodes_sum += profs[r].n_nodes;
        const std::vector<double>& qq = profs[r].q;      // qq[0] = fin du profil (0), qq[1] = dernier noeud
        size_t j = 1;
        while (j < qq.size() && qq[j] == 0.0) ++j;
        tz_sum += (double)(j - 1);
        if (j > 1) ++n_end0;
    }
    const double nodes_moy = nodes_sum / (double)N;
    const double tz_moy = tz_sum / (double)N;
    const double frac_end0 = (double)n_end0 / (double)N;
    const long j_lo = (long)std::floor(xmin / dx);
    const long j_hi = (long)std::ceil(xmax / dx);
    const size_t G = (size_t)(j_hi - j_lo + 1);
    std::vector<double> xg(G);
    for (size_t g = 0; g < G; ++g) xg[g] = (double)(j_lo + (long)g) * dx;

    // ------------------------------------------------------------ 1. profil moyen brut
    std::vector<double> zero(N, 0.0);
    std::vector<char> all(N, 1);
    std::vector<long> n_raw;
    std::vector<double> m_raw, s_raw;
    grid_stats(profs, zero, all, xg, n_raw, m_raw, s_raw);

    // ------------------------------------------------------------ 2. positions de fin et decalages
    double top_end = 0.0;
    for (size_t g = 0; g < G; ++g)
        if (xg[g] <= 0.0 && m_raw[g] > top_end) top_end = m_raw[g];
    const double L = par.level_frac * top_end;
    if (!(L > 0.0)) {
        std::printf("[noise_check] Z = %2d : profil moyen nul cote fin, pas d'analyse\n", Z);
        return false;
    }
    // a. position de fin par franchissement du niveau L (information)
    std::vector<double> xfin(N, nan);
    std::vector<char> has_fin(N, 0);
    for (size_t r = 0; r < N; ++r) {
        double xc;
        if (crossing(profs[r].x, profs[r].q, L, xc)) { xfin[r] = xc; has_fin[r] = 1; }
    }
    // b. decalage ajuste sur la chute : fenetre = zone ou le gabarit est entre 10 % et 90 % de top_end (x <= 0),
    //    elargie de la moitie de sa largeur de chaque cote ; deux passes (gabarit brut, puis gabarit realigne)
    double f_lo = 1.0e300, f_hi = -1.0e300;
    for (size_t g = 0; g < G; ++g) {
        if (xg[g] > 0.0) continue;
        if (m_raw[g] >= 0.1 * top_end && m_raw[g] <= 0.9 * top_end) {
            if (xg[g] < f_lo) f_lo = xg[g];
            if (xg[g] > f_hi) f_hi = xg[g];
        }
    }
    if (!(f_hi > f_lo)) { f_lo -= dx; f_hi += dx; }
    const double wmarg = 0.5 * (f_hi - f_lo) + dx;
    const double Dmax = 2.0 * par.pad_mm / 10.0 / A_moy;          // balayage : +- 2 pads (cm/u)
    std::vector<double> dlt(N, 0.0), dfit(N, nan);
    std::vector<char> ok(N, 0), edge(N, 0);
    std::vector<double> tpl(m_raw);
    std::vector<long> n_tpl;
    std::vector<double> s_tpl;
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t r = 0; r < N; ++r) {
            double d = 0.0;
            bool e = false;
            ok[r] = fit_shift(profs[r].x, profs[r].q, xg, tpl, G, f_lo - wmarg, f_hi + wmarg, Dmax, 400, d, e) ? 1 : 0;
            dfit[r] = ok[r] ? d : nan;
            edge[r] = e ? 1 : 0;
        }
        // decalages relatifs a la mediane
        std::vector<double> dd;
        for (size_t r = 0; r < N; ++r) if (ok[r]) dd.push_back(dfit[r]);
        std::sort(dd.begin(), dd.end());
        const double dmed = dd.empty() ? 0.0 : percentile_sorted(dd, 0.5);
        for (size_t r = 0; r < N; ++r) dlt[r] = ok[r] ? dfit[r] - dmed : 0.0;
        if (pass == 0) grid_stats(profs, dlt, ok, xg, n_tpl, tpl, s_tpl);    // gabarit realigne pour la 2e passe
    }
    long n_edge = 0;
    for (size_t r = 0; r < N; ++r) if (ok[r] && edge[r]) ++n_edge;
    // un minimum au bord du balayage (+- 2 pads) est un ajustement manque : profil exclu de la suite de l'analyse
    for (size_t r = 0; r < N; ++r)
        if (ok[r] && edge[r]) { ok[r] = 0; dlt[r] = 0.0; }
    std::vector<double> xf_ok;
    for (size_t r = 0; r < N; ++r) if (ok[r]) xf_ok.push_back(dlt[r]);
    const size_t N_ok = xf_ok.size();
    if (N_ok < 20) {
        std::printf("[noise_check] Z = %2d : %ld profil(s) avec decalage ajuste, moins de 20 : pas d'analyse\n",
                    Z, (long)N_ok);
        return false;
    }
    // decalage par franchissement, relatif a sa mediane (information)
    std::vector<double> xc_ok;
    for (size_t r = 0; r < N; ++r) if (has_fin[r]) xc_ok.push_back(xfin[r]);
    std::sort(xc_ok.begin(), xc_ok.end());
    const double xfin_med = xc_ok.empty() ? nan : percentile_sorted(xc_ok, 0.5);
    std::vector<double> d_cross_mm;
    for (size_t r = 0; r < N; ++r) if (has_fin[r]) d_cross_mm.push_back(10.0 * (xfin[r] - xfin_med) * profs[r].A);
    std::vector<double> d_cmu, d_mm, keA_ok, A_ok;
    for (size_t r = 0; r < N; ++r) {
        if (!ok[r]) continue;
        d_cmu.push_back(dlt[r]);
        d_mm.push_back(10.0 * dlt[r] * profs[r].A);
        keA_ok.push_back(profs[r].keA);
        A_ok.push_back(profs[r].A);
    }

    // ------------------------------------------------------------ 3. profils realignes
    std::vector<long> n_al;
    std::vector<double> m_al, s_al;
    grid_stats(profs, dlt, ok, xg, n_al, m_al, s_al);
    // maximum de reference du profil realigne : seulement sur les points assez peuples (un profil isole, decale
    // au-dela des autres, peut donner une valeur aberrante sur un point de bord)
    const long n_bulk_min = std::max(20L, (long)(0.1 * N_ok));
    double m_top = 0.0;
    for (size_t g = 0; g < G; ++g)
        if (n_al[g] >= n_bulk_min && m_al[g] > m_top) m_top = m_al[g];
    std::vector<char> bulk(G, 0);                    // corps de la trace sur la grille realignee
    double xb_lo = 1.0e300, xb_hi = -1.0e300;
    for (size_t g = 0; g < G; ++g) {
        if (m_al[g] >= par.bulk_frac * m_top && n_al[g] >= n_bulk_min) {
            bulk[g] = 1;
            if (xg[g] < xb_lo) xb_lo = xg[g];
            if (xg[g] > xb_hi) xb_hi = xg[g];
        }
    }
    const double x_mid = 0.5 * (xb_lo + xb_hi);

    // ------------------------------------------------------------ 4. echelle g par profil (corps de la trace)
    std::vector<double> gsc(N, 1.0);
    std::vector<double> g_ok;
    for (size_t r = 0; r < N; ++r) {
        if (!ok[r]) continue;
        const std::vector<double>& x = profs[r].x;
        const std::vector<double>& q = profs[r].q;
        double num = 0.0, den = 0.0;
        for (size_t j = 1; j < x.size(); ++j) {
            const double xp = x[j] - dlt[r];
            if (xp < xg[0] || xp > xg[G - 1]) continue;
            const size_t gi = (size_t)std::floor((xp - xg[0]) / dx + 0.5);
            if (gi >= G || !bulk[gi]) continue;
            const double m = interp_at(xg, m_al, G, xp);
            num += q[j] * m;
            den += m * m;
        }
        if (den > 0.0) gsc[r] = num / den;
        g_ok.push_back(gsc[r]);
    }

    // ------------------------------------------------------------ 5. residus aux noeuds
    // premier passage : sigma du residu par x (indice de grille le plus proche) et par niveau ; idem pour les
    // ecarts bruts (sans decalage ni echelle) par x
    const int NL = par.n_levels;
    std::vector<double> rs2(G, 0.0), rs1(G, 0.0), bs2(G, 0.0);
    std::vector<long> rn(G, 0), bn(G, 0);
    std::vector<double> ls2(NL, 0.0), lsm(NL, 0.0);
    std::vector<long> ln(NL, 0);
    for (size_t r = 0; r < N; ++r) {
        const std::vector<double>& x = profs[r].x;
        const std::vector<double>& q = profs[r].q;
        for (size_t j = 1; j < x.size(); ++j) {
            // ecart brut
            if (x[j] >= xg[0] && x[j] <= xg[G - 1]) {
                const size_t gb = (size_t)std::floor((x[j] - xg[0]) / dx + 0.5);
                if (gb < G) {
                    const double d = q[j] - interp_at(xg, m_raw, G, x[j]);
                    bs2[gb] += d * d;
                    ++bn[gb];
                }
            }
            if (!ok[r]) continue;
            if (par.n_vertex_res > 0 && j + par.n_vertex_res >= x.size()) continue;   // noeuds du vertex exclus
            const double xp = x[j] - dlt[r];
            if (xp < xg[0] || xp > xg[G - 1]) continue;
            const size_t gi = (size_t)std::floor((xp - xg[0]) / dx + 0.5);
            if (gi >= G) continue;
            const double m = interp_at(xg, m_al, G, xp);
            const double res = q[j] - gsc[r] * m;
            rs2[gi] += res * res;
            rs1[gi] += res;
            ++rn[gi];
            if (m_top > 0.0) {
                int b = (int)std::floor(m / m_top * NL);
                if (b < 0) b = 0;
                if (b > NL - 1) b = NL - 1;
                ls2[b] += res * res;
                lsm[b] += m;
                ++ln[b];
            }
        }
    }
    std::vector<double> sres(G, 0.0), mres(G, 0.0), sbrut(G, 0.0);
    for (size_t g = 0; g < G; ++g) {
        if (rn[g] > 0) { sres[g] = std::sqrt(rs2[g] / (double)rn[g]); mres[g] = rs1[g] / (double)rn[g]; }
        if (bn[g] > 0) sbrut[g] = std::sqrt(bs2[g] / (double)bn[g]);
    }

    // qualite de chaque profil (garde-fou contre les profils aberrants)
    if (qual) {
        qual->assign(N, ProfQuality());
        for (size_t r = 0; r < N; ++r) {
            ProfQuality& Q = (*qual)[r];
            Q.ok = ok[r] ? 1 : 0;
            Q.chi2 = nan;
            Q.delta_mm = ok[r] ? 10.0 * dlt[r] * profs[r].A : nan;
            Q.g = ok[r] ? gsc[r] : nan;
            Q.end_mm = ok[r] ? 10.0 * (profs[r].x[0] - dlt[r]) * profs[r].A : nan;
            if (!ok[r]) continue;
            const std::vector<double>& x = profs[r].x;
            const std::vector<double>& q = profs[r].q;
            double s2 = 0.0;
            long nz = 0;
            for (size_t j = 1; j < x.size(); ++j) {
                const double xp = x[j] - dlt[r];
                if (xp < xg[0] || xp > xg[G - 1]) continue;
                const size_t gi = (size_t)std::floor((xp - xg[0]) / dx + 0.5);
                if (gi >= G || !bulk[gi] || !(sres[gi] > 0.0)) continue;
                const double zz = (q[j] - gsc[r] * interp_at(xg, m_al, G, xp)) / sres[gi];
                s2 += zz * zz;
                ++nz;
            }
            if (nz > 0) Q.chi2 = s2 / (double)nz;
        }
    }

    // second passage : correlations entre noeuds distants de lag (residus standardises par leur sigma local)
    std::vector<double> A_sorted(A_ok);
    std::sort(A_sorted.begin(), A_sorted.end());
    const double a1 = percentile_sorted(A_sorted, 1.0 / 3.0), a2 = percentile_sorted(A_sorted, 2.0 / 3.0);
    const int LAG = par.max_lag;
    std::vector<Corr> c_all(LAG + 1), c_brut(LAG + 1), c_A[3], c_pos[2];
    for (int k = 0; k < 3; ++k) c_A[k].assign(LAG + 1, Corr());
    for (int k = 0; k < 2; ++k) c_pos[k].assign(LAG + 1, Corr());
    std::vector<double> z, zb;
    std::vector<char> zin, zbin;
    std::vector<double> zx;
    for (size_t r = 0; r < N; ++r) {
        const std::vector<double>& x = profs[r].x;
        const std::vector<double>& q = profs[r].q;
        const size_t nj = x.size();
        // ecarts bruts standardises, corps de la trace defini sur le profil moyen brut
        zb.assign(nj, 0.0);
        zbin.assign(nj, 0);
        for (size_t j = 1; j < nj; ++j) {
            if (x[j] < xg[0] || x[j] > xg[G - 1]) continue;
            const size_t gb = (size_t)std::floor((x[j] - xg[0]) / dx + 0.5);
            if (gb >= G || !(sbrut[gb] > 0.0)) continue;
            const double mb = interp_at(xg, m_raw, G, x[j]);
            if (mb < par.bulk_frac * m_top || n_raw[gb] < n_bulk_min) continue;
            zb[j] = (q[j] - mb) / sbrut[gb];
            zbin[j] = 1;
        }
        for (size_t j = 1; j < nj; ++j)
            for (int lag = 1; lag <= LAG; ++lag)
                if (j + lag < nj && zbin[j] && zbin[j + lag]) c_brut[lag].add(zb[j], zb[j + lag]);
        if (!ok[r]) continue;
        const int ka = (profs[r].A <= a1) ? 0 : ((profs[r].A <= a2) ? 1 : 2);
        z.assign(nj, 0.0);
        zin.assign(nj, 0);
        zx.assign(nj, 0.0);
        for (size_t j = 1; j < nj; ++j) {
            const double xp = x[j] - dlt[r];
            if (xp < xg[0] || xp > xg[G - 1]) continue;
            const size_t gi = (size_t)std::floor((xp - xg[0]) / dx + 0.5);
            if (gi >= G || !bulk[gi] || !(sres[gi] > 0.0)) continue;
            const double m = interp_at(xg, m_al, G, xp);
            z[j] = (q[j] - gsc[r] * m) / sres[gi];
            zin[j] = 1;
            zx[j] = xp;
        }
        for (size_t j = 1; j < nj; ++j) {
            for (int lag = 1; lag <= LAG; ++lag) {
                if (j + lag >= nj || !zin[j] || !zin[j + lag]) continue;
                c_all[lag].add(z[j], z[j + lag]);
                c_A[ka][lag].add(z[j], z[j + lag]);
                const int kp = (0.5 * (zx[j] + zx[j + lag]) < x_mid) ? 0 : 1;
                c_pos[kp][lag].add(z[j], z[j + lag]);
            }
        }
    }

    // ------------------------------------------------------------ integrale du residu
    // pour chaque profil ajuste : integrale (trapezes en x, comme l'ancrage) du residu q - g m_al(x - delta) sur tous
    // ses noeuds, rapportee a l'integrale du profil ; comparee a deux predictions : bruit independant de sigma_res, et
    // bruit de sigma_res avec la correlation mesuree rho(1 .. max_lag) (nulle au-dela)
    std::vector<double> rho_m(LAG + 1, 0.0);
    rho_m[0] = 1.0;
    for (int lag = 1; lag <= LAG; ++lag) rho_m[lag] = (c_all[lag].rho() == c_all[lag].rho()) ? c_all[lag].rho() : 0.0;
    std::vector<double> ir_rel, pw_rel, pr_rel;
    for (size_t r = 0; r < N; ++r) {
        if (!ok[r]) continue;
        const std::vector<double>& x = profs[r].x;
        const std::vector<double>& q = profs[r].q;
        const size_t nj = x.size();
        double Ip = 0.0, Ir = 0.0;
        std::vector<double> wsg(nj, 0.0);                // poids trapeze x sigma_res au noeud
        double prev_res = 0.0;                           // point 0 : fin du profil, residu nul
        for (size_t j = 1; j < nj; ++j) {
            Ip += 0.5 * (q[j] + q[j - 1]) * (x[j] - x[j - 1]);
            const double xp = x[j] - dlt[r];
            double res = 0.0, sr = 0.0;
            if (xp >= xg[0] && xp <= xg[G - 1]) {
                const size_t gi = (size_t)std::floor((xp - xg[0]) / dx + 0.5);
                res = q[j] - gsc[r] * interp_at(xg, m_al, G, xp);
                if (gi < G) sr = sres[gi];
            }
            Ir += 0.5 * (res + prev_res) * (x[j] - x[j - 1]);
            prev_res = res;
            const double wj = 0.5 * (x[j] - x[j - 1]) + ((j + 1 < nj) ? 0.5 * (x[j + 1] - x[j]) : 0.0);
            wsg[j] = wj * sr;
        }
        if (!(Ip > 0.0)) continue;
        double vw = 0.0, vr = 0.0;
        for (size_t i = 1; i < nj; ++i) {
            vw += wsg[i] * wsg[i];
            for (size_t j = 1; j < nj; ++j) {
                const size_t k = (i > j) ? i - j : j - i;
                if ((int)k <= LAG) vr += wsg[i] * wsg[j] * rho_m[k];
            }
        }
        ir_rel.push_back(Ir / Ip);
        pw_rel.push_back(std::sqrt(vw) / Ip);
        pr_rel.push_back((vr > 0.0) ? std::sqrt(vr) / Ip : 0.0);
    }
    const Stats s_ir = compute_stats(ir_rel);
    const Stats s_pw = compute_stats(pw_rel);
    const Stats s_pr = compute_stats(pr_rel);

    // ------------------------------------------------------------ resume
    const Stats sd_mm = compute_stats(d_mm);
    const Stats sd_cmu = compute_stats(d_cmu);
    const Stats sg = compute_stats(g_ok);
    long n_half = 0, n_pad = 0;
    for (size_t i = 0; i < d_mm.size(); ++i) {
        if (std::fabs(d_mm[i]) > 0.5 * par.pad_mm) ++n_half;
        if (std::fabs(d_mm[i]) > par.pad_mm) ++n_pad;
    }
    // sigma dans la chute : maximum de sigma brut et de sigma realigne cote fin (x <= 0)
    double smax_raw = 0.0, smax_al = 0.0, smax_res = 0.0;
    for (size_t g = 0; g < G; ++g) {
        if (xg[g] > 0.0) continue;
        if (s_raw[g] > smax_raw) smax_raw = s_raw[g];
        if (s_al[g] > smax_al) smax_al = s_al[g];
        if (sres[g] > smax_res) smax_res = sres[g];
    }
    // corps de la trace : sigma brut, realigne et du residu, en fraction de q (moyennes quadratiques)
    double sb2 = 0.0, sa2 = 0.0, sr2 = 0.0, qq = 0.0;
    long nb = 0;
    for (size_t g = 0; g < G; ++g) {
        if (!bulk[g]) continue;
        sb2 += s_raw[g] * s_raw[g];
        sa2 += s_al[g] * s_al[g];
        sr2 += sres[g] * sres[g];
        qq += m_al[g] * m_al[g];
        ++nb;
    }
    const double fb_raw = (qq > 0.0) ? std::sqrt(sb2 / qq) : nan;
    const double fb_al = (qq > 0.0) ? std::sqrt(sa2 / qq) : nan;
    const double fb_res = (qq > 0.0) ? std::sqrt(sr2 / qq) : nan;

    if (write_files) {
        FILE* f = open_out(par.output_dir, Z, "resume");
        std::fprintf(f, "# noise_check : resume pour Z = %d\n", Z);
        std::fprintf(f, "Z = %d\n", Z);
        std::fprintf(f, "n_profils = %ld\n", (long)N);
        std::fprintf(f, "n_ajustes = %ld   (profils avec decalage ajuste, hors bord du balayage)\n", (long)N_ok);
        std::fprintf(f, "n_bord = %ld   (minimum au bord du balayage +- 2 pads : ajustement manque, profil exclu de l'analyse)\n", n_edge);
        std::fprintf(f, "fenetre_chute = %.6g %.6g   (cm/u : gabarit entre 10 et 90 %% du max cote fin, elargie de %.4g)\n",
                     f_lo, f_hi, wmarg);
        std::fprintf(f, "A_moy = %.3f\n", A_moy);
        std::fprintf(f, "noeuds_par_profil_moyenne = %.4f\n", nodes_moy);
        std::fprintf(f, "zeros_fin_moyenne = %.4f   (noeuds nuls consecutifs a la fin du profil, cote fin de trace)\n", tz_moy);
        std::fprintf(f, "frac_fin_nulle = %.5f   (profils dont le dernier noeud est nul)\n", frac_end0);
        std::fprintf(f, "delta_noeud = %g   (cm)\n", delta);
        std::fprintf(f, "niveau_L = %.6g   (e-/cm = level_frac %g x max(q_moy, x <= 0))\n", L, par.level_frac);
        std::fprintf(f, "x_fin_mediane = %.6g   (cm/u, franchissement du niveau L)\n", xfin_med);
        std::fprintf(f, "delta_franchissement_mm_sigma_robuste = %.4g   (decalage par franchissement du niveau L, information)\n",
                     compute_stats(d_cross_mm).sigma_robust);
        std::fprintf(f, "# delta : decalage ajuste sur la chute (moindres carres contre le gabarit realigne), relatif a la mediane\n");
        std::fprintf(f, "delta_mm_mediane = %.4g\n", sd_mm.median);
        std::fprintf(f, "delta_mm_moyenne = %.4g\n", sd_mm.mean);
        std::fprintf(f, "delta_mm_ecart_type = %.4g\n", sd_mm.std_dev);
        std::fprintf(f, "delta_mm_sigma_robuste = %.4g   ((P84 - P16) / 2)\n", sd_mm.sigma_robust);
        std::fprintf(f, "delta_cmu_sigma_robuste = %.4g\n", sd_cmu.sigma_robust);
        std::fprintf(f, "frac_delta_sup_demi_pad = %.5f   (|delta| > %g mm)\n", (double)n_half / (double)N_ok, 0.5 * par.pad_mm);
        std::fprintf(f, "frac_delta_sup_pad = %.5f   (|delta| > %g mm)\n", (double)n_pad / (double)N_ok, par.pad_mm);
        std::fprintf(f, "g_moyenne = %.5g\n", sg.mean);
        std::fprintf(f, "g_ecart_type = %.4g\n", sg.std_dev);
        std::fprintf(f, "g_sigma_robuste = %.4g\n", sg.sigma_robust);
        std::fprintf(f, "corr_delta_g = %.4f\n", pearson(d_cmu, g_ok));
        std::fprintf(f, "corr_delta_keA = %.4f\n", pearson(d_mm, keA_ok));
        std::fprintf(f, "corr_delta_A = %.4f\n", pearson(d_mm, A_ok));
        std::fprintf(f, "sigma_max_fin_brut = %.6g   (e-/cm, x <= 0)\n", smax_raw);
        std::fprintf(f, "sigma_max_fin_realigne = %.6g\n", smax_al);
        std::fprintf(f, "sigma_max_fin_residu = %.6g\n", smax_res);
        std::fprintf(f, "corps_x_min = %.6g   (corps de la trace : m_al >= %g x max, n >= %ld)\n", xb_lo, par.bulk_frac, n_bulk_min);
        std::fprintf(f, "corps_x_max = %.6g\n", xb_hi);
        std::fprintf(f, "corps_sigma_sur_q_brut = %.4g\n", fb_raw);
        std::fprintf(f, "corps_sigma_sur_q_realigne = %.4g\n", fb_al);
        std::fprintf(f, "corps_sigma_sur_q_residu = %.4g\n", fb_res);
        std::fprintf(f, "rho1_residu = %.4f   (correlation du residu entre noeuds voisins, corps de la trace)\n", c_all[1].rho());
        std::fprintf(f, "rho1_brut = %.4f   (meme chose sur les ecarts bruts q - q_moy)\n", c_brut[1].rho());
        std::fprintf(f, "A_tiers = %g %g   (limites des tiers de A)\n", a1, a2);
    std::fprintf(f, "integrale_residu_sigma_rel = %.4g   (ecart-type de integrale(residu) / integrale(profil))\n", s_ir.std_dev);
    std::fprintf(f, "integrale_residu_sigma_rel_robuste = %.4g\n", s_ir.sigma_robust);
    std::fprintf(f, "integrale_prediction_independant = %.4g   (mediane, bruit independant de sigma_res)\n", s_pw.median);
    std::fprintf(f, "integrale_prediction_rho = %.4g   (mediane, sigma_res et rho mesure jusqu'a %d noeuds)\n", s_pr.median, LAG);
        std::fclose(f);

        f = open_out(par.output_dir, Z, "x");
        std::fprintf(f, "# noise_check Z = %d : par point de grille (pas %g cm/u)\n", Z, dx);
        std::fprintf(f, "# x : r/A (cm/u), 0 = ancrage ; brut : profils ancres ; al : profils realignes sur la position de fin ;\n");
        std::fprintf(f, "# residu : q - g m_al aux noeuds (n_res noeuds ; moy_res = moyenne du residu) ; corps : 1 = corps de la trace\n");
        std::fprintf(f, "# colonnes : x  n_brut  q_moy  sigma_brut  n_al  m_al  sigma_al  n_res  sigma_res  moy_res  sigma_brut_noeuds  corps\n");
        for (size_t g = 0; g < G; ++g)
            std::fprintf(f, "%.7e %6ld %.7e %.7e %6ld %.7e %.7e %7ld %.7e %.7e %.7e %d\n", xg[g], n_raw[g], m_raw[g], s_raw[g],
                         n_al[g], m_al[g], s_al[g], rn[g], sres[g], mres[g] + 0.0, sbrut[g], (int)bulk[g]);
        std::fclose(f);

        f = open_out(par.output_dir, Z, "niveau");
        std::fprintf(f, "# noise_check Z = %d : sigma du residu par tranche de niveau m_al / max(m_al)\n", Z);
        std::fprintf(f, "# colonnes : niveau_bas  niveau_haut  m_moyen (e-/cm)  n_noeuds  sigma_res (e-/cm)  sigma_res / m_moyen\n");
        for (int b = 0; b < NL; ++b) {
            const double mm = (ln[b] > 0) ? lsm[b] / (double)ln[b] : nan;
            const double sr = (ln[b] > 0) ? std::sqrt(ls2[b] / (double)ln[b]) : nan;
            std::fprintf(f, "%.4f %.4f %.7e %8ld %.7e %.5e\n", (double)b / NL, (double)(b + 1) / NL, mm, ln[b], sr,
                         (mm > 0.0) ? sr / mm : nan);
        }
        std::fclose(f);

        f = open_out(par.output_dir, Z, "rho");
        std::fprintf(f, "# noise_check Z = %d : correlation entre noeuds distants de lag, corps de la trace\n", Z);
        std::fprintf(f, "# residu (q - g m_al, standardise par sigma_res local) : tous, tiers de A (A <= %g, <= %g, au-dela),\n", a1, a2);
        std::fprintf(f, "#   moitie de trace (x < %g : cote ancrage ; au-dela : cote vertex) ; brut : q - q_moy standardise, sans realignement\n", x_mid);
        std::fprintf(f, "# colonnes : lag  n_paires  rho_residu  rho_brut  rho_A1  rho_A2  rho_A3  rho_cote_ancrage  rho_cote_vertex\n");
        for (int lag = 1; lag <= LAG; ++lag)
            std::fprintf(f, "%d %8ld %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n", lag, c_all[lag].n, c_all[lag].rho(), c_brut[lag].rho(),
                         c_A[0][lag].rho(), c_A[1][lag].rho(), c_A[2][lag].rho(), c_pos[0][lag].rho(), c_pos[1][lag].rho());
        std::fclose(f);

        f = open_out(par.output_dir, Z, "profils");
        std::fprintf(f, "# noise_check Z = %d : un profil par ligne (ordre de lecture du fichier de reco_profil)\n", Z);
        std::fprintf(f, "# x_fin : franchissement du niveau L (cm/u, repere ancre) ; delta : decalage ajuste sur la chute, relatif a\n");
        std::fprintf(f, "#   la mediane (cm/u et mm) ; bord = 1 : minimum au bord du balayage ; g : echelle sur le corps de la trace\n");
        std::fprintf(f, "# colonnes : A  KEsurA_app  n_nodes  ajuste  bord  x_fin  delta_cmu  delta_mm  g\n");
        for (size_t r = 0; r < N; ++r)
            std::fprintf(f, "%d %.6f %d %d %d %.7e %.7e %.6f %.6f\n", profs[r].A, profs[r].keA, profs[r].n_nodes, (int)ok[r],
                         (int)edge[r], has_fin[r] ? xfin[r] : nan, ok[r] ? dlt[r] : nan,
                         ok[r] ? 10.0 * dlt[r] * profs[r].A : nan, ok[r] ? gsc[r] : nan);
        std::fclose(f);

        std::printf("[noise_check] Z = %2d : %ld profils (%ld ajustes) ; delta : sigma robuste %.3g mm, |delta| > %g mm : %.2f %%, "
                    "> %g mm : %.2f %% ; g : sigma robuste %.3g ; sigma max fin brut / realigne / residu = %.3g / %.3g / %.3g ; "
                    "corps sigma/q brut / realigne / residu = %.3g / %.3g / %.3g ; rho1 residu = %.3f, brut = %.3f ; "
                "integrale du residu : %.3g (prediction independant %.3g, avec rho %.3g) ; "
                "noeuds par profil %.2f, zeros en fin %.3f (%.1f %% des profils)\n",
                    Z, (long)N, (long)N_ok, sd_mm.sigma_robust, 0.5 * par.pad_mm, 100.0 * n_half / N_ok, par.pad_mm,
                    100.0 * n_pad / N_ok, sg.sigma_robust, smax_raw, smax_al, smax_res, fb_raw, fb_al, fb_res,
                    c_all[1].rho(), c_brut[1].rho(), s_ir.std_dev, s_pw.median, s_pr.median, nodes_moy, tz_moy,
                    100.0 * frac_end0);
    }
    if (out) {
        out->N = (long)N;
        out->N_ok = (long)N_ok;
        out->n_edge = n_edge;
        out->A_moy = A_moy;
        out->nodes_moy = nodes_moy;
        out->tz_moy = tz_moy;
        out->dx = dx;
        out->xg = xg;
        out->n_al = n_al;
        out->n_res = rn;
        out->m_al = m_al;
        out->s_al = s_al;
        out->sres = sres;
        out->sigma_delta_mm = sd_mm.sigma_robust;
        out->std_delta_mm = sd_mm.std_dev;
        out->mean_g = sg.mean;
        out->sigma_g = sg.sigma_robust;
        out->corr_dg = pearson(d_mm, g_ok);
        out->frac_half_pad = (double)n_half / (double)N_ok;
        out->frac_pad = (double)n_pad / (double)N_ok;
        out->rho.assign(LAG + 1, 1.0);
        out->rho_brut.assign(LAG + 1, 1.0);
        for (int lag = 1; lag <= LAG; ++lag) {
            out->rho[lag] = c_all[lag].rho();
            out->rho_brut[lag] = c_brut[lag].rho();
        }
        out->x_bulk_lo = xb_lo;
        out->x_bulk_hi = xb_hi;
    }
    return true;
}

} // namespace

bool analyse_noise_Z(int Z, const std::vector<Prof>& profs, double delta, const NoiseCheckParams& par,
                     bool write_files, NoiseSummary* out, std::vector<ProfQuality>* qual)
{
    return check_Z(Z, profs, delta, par, write_files, out, qual);
}

// ---------------------------------------------------------------------------
namespace {
// mediane et ecart robuste (1.4826 x mediane des ecarts absolus) des valeurs finies
void robust(const std::vector<double>& v, double& med, double& s)
{
    std::vector<double> w;
    for (size_t i = 0; i < v.size(); ++i) if (v[i] == v[i]) w.push_back(v[i]);
    if (w.empty()) { med = 0.0; s = 0.0; return; }
    std::sort(w.begin(), w.end());
    med = percentile_sorted(w, 0.5);
    for (size_t i = 0; i < w.size(); ++i) w[i] = std::fabs(w[i] - med);
    std::sort(w.begin(), w.end());
    s = 1.4826 * percentile_sorted(w, 0.5);
}
} // namespace

AberrantCount filter_aberrant(int Z, std::vector<Prof>& profs, double delta, const NoiseCheckParams& par,
                              const std::string& list_dir, const char* tag)
{
    AberrantCount C;
    C.n_in = (long)profs.size();
    if (!(par.k_aberrant > 0.0)) return C;
    std::vector<ProfQuality> Q;
    if (!check_Z(Z, profs, delta, par, false, 0, &Q)) return C;
    const size_t N = profs.size();
    // chi2 : moyenne sur peu de degres de liberte effectifs (noeuds correles), distribution tres dissymetrique ; le
    // seuil robuste est pris sur log(chi2), presque symetrique
    std::vector<double> vc, vd, vg, ve;
    for (size_t r = 0; r < N; ++r) {
        if (!Q[r].ok) continue;
        vc.push_back((Q[r].chi2 > 0.0) ? std::log(Q[r].chi2) : std::numeric_limits<double>::quiet_NaN());
        vd.push_back(Q[r].delta_mm);
        vg.push_back(Q[r].g);
        ve.push_back(Q[r].end_mm);
    }
    double mc, sc, md, sd, mg, sg, me, se;
    robust(vc, mc, sc);
    robust(vd, md, sd);
    robust(vg, mg, sg);
    robust(ve, me, se);
    const double k = par.k_aberrant;
    C.s_chi2 = std::exp(mc + k * sc);                 // seuil sur chi2 (applique a log chi2)
    C.s_delta = k * sd;
    C.s_g = k * sg;
    C.s_fin = k * se;
    std::vector<Prof> kept;
    std::vector<size_t> out_idx;
    std::vector<std::string> why;
    kept.reserve(N);
    for (size_t r = 0; r < N; ++r) {
        std::string w;
        if (!Q[r].ok) {
            w = "ajustement";
            ++C.n_fit;
        } else {
            if (Q[r].chi2 == Q[r].chi2 && sc > 0.0 && Q[r].chi2 > C.s_chi2) { w += "chi2,"; ++C.n_chi2; }
            if (sd > 0.0 && std::fabs(Q[r].delta_mm - md) > C.s_delta) { w += "delta,"; ++C.n_delta; }
            if (sg > 0.0 && std::fabs(Q[r].g - mg) > C.s_g) { w += "g,"; ++C.n_g; }
            // fin de trace : information seulement (une rallonge longue est un comportement de la reco, pas un echec
            // de la charge ; elle doit rester dans la population)
            if (se > 0.0 && std::fabs(Q[r].end_mm - me) > C.s_fin) ++C.n_fin;
            if (!w.empty()) w.erase(w.size() - 1);
        }
        if (w.empty()) kept.push_back(profs[r]);
        else { out_idx.push_back(r); why.push_back(w); }
    }
    C.n_out = (long)out_idx.size();
    if (!list_dir.empty()) {
        make_dir(list_dir);
        char path[2048];
        std::snprintf(path, sizeof(path), "%s/aberrants_Z%d.txt", list_dir.c_str(), Z);
        FILE* f = std::fopen(path, "w");
        if (f) {
            std::fprintf(f, "# garde-fou Z = %d : %ld profils ecartes sur %ld (k_aberrant = %g)\n", Z, C.n_out, C.n_in, k);
            std::fprintf(f, "# seuils : chi2 > %.4g (mediane %.4g, seuil robuste sur log chi2) ; |delta - %.4g| > %.4g mm ; "
                            "|g - %.5g| > %.4g\n", C.s_chi2, std::exp(mc), md, C.s_delta, mg, C.s_g);
            std::fprintf(f, "# chi2 : moyenne de (residu / sigma)^2 sur le corps ; fin : position de la fin du profil par rapport\n");
            std::fprintf(f, "#   a la chute realignee (mm), pour information (pas un critere ; %ld profils au-dela de |fin - %.4g| > %.4g mm) ;\n",
                         C.n_fin, me, C.s_fin);
            std::fprintf(f, "#   ajustement : decalage non ajuste ou minimum au bord du balayage\n");
            std::fprintf(f, "# colonnes : evenement  fragment  A  KE_sur_A  noeuds  chi2  delta_mm  g  fin_mm  raisons\n");
            for (size_t i = 0; i < out_idx.size(); ++i) {
                const size_t r = out_idx[i];
                std::fprintf(f, "%ld %d %d %.5f %d %.4g %.4g %.5g %.4g %s\n", profs[r].ev, profs[r].frag, profs[r].A,
                             profs[r].keA, profs[r].n_nodes, Q[r].chi2, Q[r].delta_mm, Q[r].g, Q[r].end_mm, why[i].c_str());
            }
            std::fclose(f);
        }
    }
    const double frac = C.n_in > 0 ? 100.0 * C.n_out / C.n_in : 0.0;
    std::printf("[%s] Z = %2d : garde-fou : %ld profil(s) ecarte(s) sur %ld (%.2f %%) ; chi2 %ld (seuil %.3g), delta %ld, "
                "g %ld, ajustement %ld ; fin longue (non ecartee) %ld%s\n", tag, Z, C.n_out, C.n_in, frac, C.n_chi2,
                C.s_chi2, C.n_delta, C.n_g, C.n_fit, C.n_fin,
                (frac > 1.0 && C.n_in >= 500) ? " ; ATTENTION : plus de 1 %, le seuil touche peut-etre les queues normales" : "");
    profs.swap(kept);
    return C;
}

// ---------------------------------------------------------------------------
void run_noise_check(const RecoFile& rf, const BuildTableParams& sel, const NoiseCheckParams& par)
{
    std::printf("\n=== noise_check ===\n");
    std::printf("  Z :");
    for (size_t i = 0; i < par.Zs.size(); ++i) std::printf(" %d", par.Zs[i]);
    std::printf(" ; level_frac = %g, bulk_frac = %g, max_lag = %d, n_levels = %d, pad = %g mm, k_aberrant = %g\n",
                par.level_frac, par.bulk_frac, par.max_lag, par.n_levels, par.pad_mm, par.k_aberrant);
    std::printf("  selection et ancrage comme build_table : eps_ref = %g MeV/u, W = %g eV, require_contained = %d, "
                "n_skip = %d, dkg = %g cm\n", sel.eps_ref, sel.W_eV, sel.require_contained, sel.n_skip, sel.dkg);
    if (!rf.has_truth()) {
        std::printf("  pas de verite dans le fichier : aucun fragment etiquete, rien a faire\n");
        return;
    }
    make_dir(par.output_dir);
    std::map<int, std::vector<Prof> > byZ;
    std::map<int, ZCount> cnt;
    SelectionStats st;
    collect_profiles(rf, sel, par.Zs, byZ, cnt, st);
    std::printf("  evenements : %ld, fragments examines : %ld (lourds %ld, legers %ld), etiquetes : %ld, non contenus ecartes : %ld\n",
                st.n_ev, st.n_frag, st.n_H, st.n_L, st.n_lab, st.n_notc);
    for (size_t i = 0; i < par.Zs.size(); ++i) {
        const int Z = par.Zs[i];
        std::map<int, std::vector<Prof> >::const_iterator it = byZ.find(Z);
        if (it == byZ.end()) {
            std::printf("[noise_check] Z = %2d : aucun profil\n", Z);
            continue;
        }
        std::vector<Prof> pz(it->second);
        filter_aberrant(Z, pz, rf.delta(), par, par.output_dir, "noise_check");
        check_Z(Z, pz, rf.delta(), par, true, 0, 0);
    }
    std::printf("[noise_check] fichiers dans %s\n", par.output_dir.c_str());
}
