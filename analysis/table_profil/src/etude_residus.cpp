// etude_residus.cpp : voir etude_residus.hpp
#include "etude_residus.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

bool fini(double v) { return v == v; }

// grille fine du profil moyen
struct Fine {
    std::vector<double> xf, muf;
    double dxf;
    int sp;
};

// grille (cases de position, pas delta / A_moy) et profil moyen (grille sp fois plus fine, alignee : point fin
// sp g = point grossier g) a partir des positions x des noeuds ; fin du profil : x_fin = x[n-1] - delta / A
void grille_et_moyenne(const std::vector<size_t>& idx, const std::vector<EtudeFrag>& F, double delta,
                       const EtudeParams& par, ZMoyenne& Mz, Fine& fi)
{
    const size_t N = idx.size();
    double A_sum = 0.0, xmin = 1.0e300, xmax = -1.0e300;
    for (size_t r = 0; r < N; ++r) {
        const EtudeFrag& f = F[idx[r]];
        A_sum += f.A;
        const double xfin = f.x[f.n - 1] - delta / f.A;
        if (xfin < xmin) xmin = xfin;
        if (f.x[0] > xmax) xmax = f.x[0];
    }
    Mz.N = (long)N;
    Mz.A_moy = A_sum / (double)N;
    Mz.dx = delta / Mz.A_moy;
    const double dx = Mz.dx;
    const long j_lo = (long)std::floor(xmin / dx) - 1;
    const long j_hi = (long)std::ceil(xmax / dx);
    const size_t G = (size_t)(j_hi - j_lo + 1);
    Mz.xg.resize(G);
    for (size_t g = 0; g < G; ++g) Mz.xg[g] = (double)(j_lo + (long)g) * dx;

    // profil moyen sur la grille fine : l'erreur d'interpolation de mu entre deux points, commune a tous les
    // noeuds d'un profil (ils ont tous la meme position par rapport a la grille), est divisee par sp^2
    fi.sp = (par.mu_sous_pas > 0) ? par.mu_sous_pas : 1;
    const size_t GF = (G - 1) * (size_t)fi.sp + 1;
    fi.dxf = dx / fi.sp;
    fi.xf.resize(GF);
    for (size_t g = 0; g < GF; ++g) fi.xf[g] = Mz.xg[0] + (double)g * fi.dxf;
    std::vector<double> s1(GF, 0.0);
    std::vector<long> nf(GF, 0);
    std::vector<double> xs, qs;
    for (size_t r = 0; r < N; ++r) {
        const EtudeFrag& f = F[idx[r]];
        const int n = f.n;
        xs.assign(n + 1, 0.0);
        qs.assign(n + 1, 0.0);
        xs[0] = f.x[n - 1] - delta / f.A;          // fin du profil, q = 0
        for (int j = 1; j <= n; ++j) { xs[j] = f.x[n - j]; qs[j] = f.q[n - j] / f.cnorm; }
        size_t i = 0;
        for (size_t g = 0; g < GF; ++g) {
            const double X = fi.xf[g];
            double val;
            if (X < xs[0]) {
                val = 0.0;
            } else {
                if (X > xs[n]) break;
                while (i + 1 < (size_t)n && xs[i + 1] < X) ++i;
                const double h = xs[i + 1] - xs[i];
                double t = (h > 0.0) ? (X - xs[i]) / h : 0.0;
                if (t < 0.0) t = 0.0;
                if (t > 1.0) t = 1.0;
                val = qs[i] + t * (qs[i + 1] - qs[i]);
            }
            s1[g] += val;
            ++nf[g];
        }
    }
    fi.muf.assign(GF, NaN);
    for (size_t g = 0; g < GF; ++g)
        if (nf[g] >= (long)par.n_min_pt) fi.muf[g] = s1[g] / (double)nf[g];
    // cote vertex : au-dela du dernier point defini, prolongement lineaire sur 3 noeuds au plus (pente des 2 derniers
    // noeuds), pour que les noeuds du vertex des profils les plus longs (ou decales) aient un mu (sinon ils seraient
    // ecartes, selon leur longueur ou leur decalage)
    {
        long gl = -1;
        for (size_t g = 0; g < GF; ++g) if (fini(fi.muf[g])) gl = (long)g;
        const long w = 2L * fi.sp;
        if (gl >= w && fini(fi.muf[gl - w])) {
            const double pente = (fi.muf[gl] - fi.muf[gl - w]) / (double)w;
            for (long g = gl + 1; g < (long)GF && g <= gl + 3L * fi.sp; ++g) {
                const double v = fi.muf[gl] + pente * (double)(g - gl);
                fi.muf[g] = (v > 0.0) ? v : 0.0;
            }
        }
    }
    Mz.nmu.assign(G, 0);
    Mz.mu.assign(G, NaN);
    Mz.mu_max = 0.0;
    for (size_t g = 0; g < G; ++g) {
        Mz.nmu[g] = nf[g * fi.sp];
        Mz.mu[g] = fi.muf[g * fi.sp];
        if (fini(Mz.mu[g]) && Mz.mu[g] > Mz.mu_max) Mz.mu_max = Mz.mu[g];
    }
}

// ancrage total : chaque profil est place pour que l'integrale du profil moyen, depuis la fin, jusqu'a son
// noeud du vertex, vaille sa propre charge par nucleon Q/A ; origine x = 0 : point ou cette integrale vaut Q_ref
// (comme l'ancrage fin, pour garder des x comparables). Renvoie l'ecart rms du deplacement du vertex (cm/u).
double placer_total(const std::vector<size_t>& idx, std::vector<EtudeFrag>& F, double delta, double Q_ref,
                    const Fine& fi)
{
    const size_t GF = fi.xf.size();
    // integrale cumulee du profil moyen sur sa zone definie (contigue depuis le debut de la grille)
    std::vector<double> C(GF, 0.0);
    size_t g_last = 0;
    for (size_t g = 1; g < GF; ++g) {
        if (!fini(fi.muf[g]) || !fini(fi.muf[g - 1])) break;
        C[g] = C[g - 1] + 0.5 * (fi.muf[g] + fi.muf[g - 1]) * fi.dxf;
        g_last = g;
    }
    // abscisse ou C atteint T (interpolation lineaire ; au-dela de la zone definie : prolongement avec la
    // derniere valeur de mu)
    struct Inv {
        static double at(const std::vector<double>& C, const std::vector<double>& xf, const std::vector<double>& muf,
                         size_t g_last, double dxf, double T)
        {
            if (T <= C[0]) return xf[0];
            for (size_t g = 1; g <= g_last; ++g)
                if (C[g] >= T) {
                    const double d = C[g] - C[g - 1];
                    return xf[g - 1] + ((d > 0.0) ? (T - C[g - 1]) / d : 0.0) * dxf;
                }
            const double m = muf[g_last];
            return xf[g_last] + ((m > 0.0) ? (T - C[g_last]) / m : 0.0);
        }
    };
    const double x0 = Inv::at(C, fi.xf, fi.muf, g_last, fi.dxf, Q_ref);
    double s2 = 0.0;
    for (size_t r = 0; r < idx.size(); ++r) {
        EtudeFrag& f = F[idx[r]];
        const double xv = Inv::at(C, fi.xf, fi.muf, g_last, fi.dxf, f.Q / f.A) - x0;
        s2 += (xv - f.x[0]) * (xv - f.x[0]);
        for (int m = 0; m < f.n; ++m) f.x[m] = xv - m * delta / f.A;
    }
    return idx.empty() ? 0.0 : std::sqrt(s2 / (double)idx.size());
}

void un_Z(int Z, const std::vector<size_t>& idx, std::vector<EtudeFrag>& F, double delta, const EtudeParams& par,
          const std::string& ancrage, ZMoyenne& Mz)
{
    const size_t N = idx.size();
    Mz.Z = Z;
    Mz.xfin_ext = NaN;
    Fine fi;
    grille_et_moyenne(idx, F, delta, par, Mz, fi);
    if (ancrage == "total") {
        const double Q_ref = par.eps_ref * 1.0e6 / par.W_eV;
        std::printf("[residus] Z = %2d, ancrage total : deplacement rms du vertex (cm/u) :", Z);
        for (int it = 0; it < par.ancrage_iter; ++it) {
            std::printf(" %.3g", placer_total(idx, F, delta, Q_ref, fi));
            grille_et_moyenne(idx, F, delta, par, Mz, fi);
        }
        std::printf("\n");
    }
    Mz.xf = fi.xf;
    Mz.muf = fi.muf;
    Mz.dxf = fi.dxf;
    const double dx = Mz.dx;
    const std::vector<double>& xg = Mz.xg;
    const size_t G = xg.size(), GF = fi.xf.size();

    // --- residus aux noeuds
    for (size_t r = 0; r < N; ++r) {
        EtudeFrag& f = F[idx[r]];
        f.r.assign(f.n, NaN);
        f.mun.assign(f.n, NaN);
        f.e.assign(f.n, NaN);
        f.b.assign(f.n, -1);
        for (int m = 0; m < f.n; ++m) {
            const double tf = (f.x[m] - fi.xf[0]) / fi.dxf;
            const long g0 = (long)std::floor(tf);
            if (g0 < 0 || g0 + 1 >= (long)GF) continue;
            const double a = fi.muf[g0], bb = fi.muf[g0 + 1];
            if (!fini(a) || !fini(bb)) continue;
            const double fr = tf - (double)g0;
            f.mun[m] = f.cnorm * (a + fr * (bb - a));
            f.r[m] = f.q[m] - f.mun[m];
            const double t = (f.x[m] - xg[0]) / dx;
            const long gb = (long)std::floor(t + 0.5);
            if (gb >= 0 && gb < (long)G) f.b[m] = (int)gb;
        }
    }

    // --- moyenne et ecart-type du residu par case
    std::vector<double> rs1(G, 0.0), rs2(G, 0.0);
    Mz.rn.assign(G, 0);
    for (size_t r = 0; r < N; ++r) {
        const EtudeFrag& f = F[idx[r]];
        for (int m = 0; m < f.n; ++m) {
            const int bm = f.b[m];
            if (bm < 0 || !fini(f.r[m])) continue;
            rs1[bm] += f.r[m];
            rs2[bm] += f.r[m] * f.r[m];
            ++Mz.rn[bm];
        }
    }
    Mz.mres.assign(G, NaN);
    Mz.sres.assign(G, NaN);
    for (size_t g = 0; g < G; ++g) {
        const long n = Mz.rn[g];
        if (n < (long)par.n_min_pt) continue;
        Mz.mres[g] = rs1[g] / (double)n;
        const double v = (rs2[g] - rs1[g] * rs1[g] / (double)n) / (double)(n - 1);
        Mz.sres[g] = (v > 0.0) ? std::sqrt(v) : 0.0;
    }

    // --- residu reduit
    for (size_t r = 0; r < N; ++r) {
        EtudeFrag& f = F[idx[r]];
        for (int m = 0; m < f.n; ++m) {
            const int bm = f.b[m];
            if (bm < 0 || !fini(f.r[m]) || !fini(Mz.mres[bm]) || !(Mz.sres[bm] > 0.0)) continue;
            f.e[m] = (f.r[m] - Mz.mres[bm]) / Mz.sres[bm];
        }
    }
}

} // namespace

void etude_residus(std::vector<EtudeFrag>& F, double delta, const EtudeParams& par, const std::string& ancrage,
                   std::map<int, ZMoyenne>& M)
{
    M.clear();
    std::map<int, std::vector<size_t> > parZ;
    for (size_t i = 0; i < F.size(); ++i) {
        F[i].r.clear();
        F[i].e.clear();
        F[i].mun.clear();
        F[i].b.clear();
        parZ[F[i].Z].push_back(i);
    }
    for (std::map<int, std::vector<size_t> >::const_iterator it = parZ.begin(); it != parZ.end(); ++it) {
        if ((long)it->second.size() < (long)par.n_min) continue;
        un_Z(it->first, it->second, F, delta, par, ancrage, M[it->first]);
    }
}
