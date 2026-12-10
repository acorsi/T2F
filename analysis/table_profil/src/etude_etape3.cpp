// etude_etape3.cpp : voir etude_etape3.hpp
#include "etude_etape3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

bool fini(double v) { return v == v; }

// accumulateur de correlation de Pearson (sommes additives)
struct Pa {
    double sa, sb, sab, saa, sbb;
    long n;
    Pa() : sa(0), sb(0), sab(0), saa(0), sbb(0), n(0) {}
    void add(double a, double b) { sa += a; sb += b; sab += a * b; saa += a * a; sbb += b * b; ++n; }
    double rho() const
    {
        if (n < 2) return NaN;
        const double c = sab / n - (sa / n) * (sb / n);
        const double va = saa / n - (sa / n) * (sa / n);
        const double vb = sbb / n - (sb / n) * (sb / n);
        return (va > 0.0 && vb > 0.0) ? c / std::sqrt(va * vb) : NaN;
    }
};

// cellule (tranche, longueur)
struct Cell {
    int ii, n;
    long N;
    std::vector<double> s1, s2, s3, s4;      // sommes par noeud de e, e^2, e^3, e^4
    std::vector<double> sp;                  // sommes des produits e_i e_j (n x n)
    std::vector<double> sa;                  // sommes de w_m sigma_m (sigma brut du residu au noeud : contrainte de charge)
    std::vector<size_t> idx;                 // fragments de la cellule
    Cell() : ii(0), n(0), N(0) {}
};

double centile(const std::vector<double>& v, double p)
{
    if (v.empty()) return NaN;
    const double x = p * (double)(v.size() - 1);
    const size_t i = (size_t)x;
    if (i + 1 >= v.size()) return v.back();
    const double f = x - (double)i;
    return v[i] * (1.0 - f) + v[i + 1] * f;
}

double correlation(const std::vector<double>& a, const std::vector<double>& b)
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

FILE* ouvrir(const std::string& dir, const std::string& nom)
{
    const std::string path = dir + "/" + nom;
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    return f;
}

void ecrire_matrice(const std::string& dir, const char* prefixe, int ii, int n, const std::vector<double>& A)
{
    char nom[96];
    std::snprintf(nom, sizeof(nom), "%s_t%d_n%d.txt", prefixe, ii, n);
    FILE* f = ouvrir(dir, nom);
    std::fprintf(f, "# %s : tranche %d, n = %d ; ligne i, colonne j (noeud 0 = vertex)\n", prefixe, ii, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) std::fprintf(f, "%s%.5f", j ? " " : "", A[i * n + j]);
        std::fprintf(f, "\n");
    }
    std::fclose(f);
}

} // namespace

void etude_jacobi(std::vector<double> a, int n, std::vector<double>& w, std::vector<double>& v)
{
    v.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) v[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += a[p * n + q] * a[p * n + q];
        if (off < 1.0e-24) break;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                if (std::fabs(apq) < 1.0e-300) continue;
                const double app = a[p * n + p], aqq = a[q * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                // A <- J^T A J, rotation dans le plan (p, q)
                for (int k = 0; k < n; ++k) {
                    const double akp = a[k * n + p], akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    const double apk = a[p * n + k], aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = v[k * n + p], vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
    }
    // tri decroissant
    std::vector<std::pair<double, int> > o(n);
    for (int k = 0; k < n; ++k) o[k] = std::make_pair(-a[k * n + k], k);
    std::sort(o.begin(), o.end());
    std::vector<double> vs((size_t)n * n);
    w.resize(n);
    for (int k = 0; k < n; ++k) {
        w[k] = -o[k].first;
        const int c = o[k].second;
        // signe : composante de plus grande valeur absolue positive (lisibilite des graphes)
        int im = 0;
        for (int i = 1; i < n; ++i)
            if (std::fabs(v[i * n + c]) > std::fabs(v[im * n + c])) im = i;
        const double sg = (v[im * n + c] < 0.0) ? -1.0 : 1.0;
        for (int i = 0; i < n; ++i) vs[i * n + k] = sg * v[i * n + c];
    }
    v.swap(vs);
}

void etude_etape3(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta,
                  const EtudeParams& par, const std::string& dir)
{
    if (par.incl_bornes.size() < 2) throw std::runtime_error("etape 3 : incl_bornes doit donner au moins deux bornes");
    const std::vector<double>& ei = par.incl_bornes;
    const int NI = (int)ei.size() - 1;
    const int LAG = par.max_lag, NL = LAG + 1, NB = par.n_bord;
    const int K = par.n_modes;

    // --- rho du modele (tous Z, toutes longueurs) par tranche : interieur, fin, vertex
    std::vector<Pa> Ri(NI * NL), Rf(NI * NB * NL), Rv(NI * NB * NL);
    std::map<long, Cell> cells;
    long n_incomplet = 0, n_hors = 0;
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.e.empty()) continue;
        if (f.incl < ei[0] || f.incl > ei[NI]) { ++n_hors; continue; }
        int ii = 0;
        while (ii < NI - 1 && f.incl >= ei[ii + 1]) ++ii;
        const int n = f.n;
        bool complet = true;
        for (int m = 0; m < n; ++m) if (!fini(f.e[m])) complet = false;
        for (int m = 0; m < n; ++m) {
            if (!fini(f.e[m])) continue;
            const int kf = n - 1 - m;
            for (int L = 1; L <= LAG && L <= m; ++L) {
                const int j = m - L;
                if (!fini(f.e[j])) continue;
                const double a = f.e[m], b = f.e[j];
                if (kf >= par.interieur_fin && j >= par.interieur_vertex) Ri[ii * NL + L].add(a, b);
                if (kf < NB) Rf[(ii * NB + kf) * NL + L].add(a, b);
                if (j < NB) Rv[(ii * NB + j) * NL + L].add(a, b);
            }
        }
        if (!complet) { ++n_incomplet; continue; }
        Cell& c = cells[(long)ii * 1000 + n];
        if (c.N == 0) {
            c.ii = ii;
            c.n = n;
            c.s1.assign(n, 0.0); c.s2.assign(n, 0.0); c.s3.assign(n, 0.0); c.s4.assign(n, 0.0);
            c.sp.assign((size_t)n * n, 0.0);
            c.sa.assign(n, 0.0);
        }
        ++c.N;
        c.idx.push_back(i);
        {
            const ZMoyenne& Mz = M.find(f.Z)->second;
            for (int a = 0; a < n; ++a) {
                const double sg = (f.b[a] >= 0) ? Mz.sres[f.b[a]] : NaN;
                c.sa[a] += (a == 0 ? 0.5 * delta : delta) * (fini(sg) ? sg : 0.0);
            }
        }
        for (int a = 0; a < n; ++a) {
            const double x = f.e[a];
            c.s1[a] += x; c.s2[a] += x * x; c.s3[a] += x * x * x; c.s4[a] += x * x * x * x;
            for (int b = a; b < n; ++b) c.sp[a * n + b] += x * f.e[b];
        }
    }

    // --- rho du modele : fichier
    FILE* f = ouvrir(dir, "modele_rho.txt");
    std::fprintf(f, "# etude_residu etape 3 : rho du modele simple, tous Z, toutes longueurs, par tranche d'inclinaison\n");
    std::fprintf(f, "# zone 0 : interieur (k = -1) ; zone 1 : fin (k = k_fin) ; zone 2 : vertex (k = k_vtx)\n");
    std::fprintf(f, "# colonnes : tranche  zone  k  lag  n  rho\n");
    for (int ii = 0; ii < NI; ++ii) {
        for (int L = 1; L <= LAG; ++L)
            std::fprintf(f, "%d 0 -1 %d %ld %.5f\n", ii, L, Ri[ii * NL + L].n, Ri[ii * NL + L].rho());
        for (int z = 1; z <= 2; ++z)
            for (int k = 0; k < NB; ++k)
                for (int L = 1; L <= LAG; ++L) {
                    const Pa& p = (z == 1) ? Rf[(ii * NB + k) * NL + L] : Rv[(ii * NB + k) * NL + L];
                    if (p.n < par.n_min_pt) continue;
                    std::fprintf(f, "%d %d %d %d %ld %.5f\n", ii, z, k, L, p.n, p.rho());
                }
    }
    std::fclose(f);

    // --- cellules
    FILE* fc = ouvrir(dir, "cellules.txt");
    std::fprintf(fc, "# etude_residu etape 3 : cellules (tranche d'inclinaison, nombre de noeuds), tous Z\n");
    std::fprintf(fc, "# profils ecartes : hors des bornes d'inclinaison %ld, residu non defini sur un noeud %ld\n", n_hors,
                 n_incomplet);
    std::fprintf(fc, "# analysee = 1 si N >= n_min_cov = %d\n", par.n_min_cov);
    std::fprintf(fc, "# colonnes : tranche  incl_bas  incl_haut  n  N  analysee\n");
    FILE* fs = ouvrir(dir, "spectre.txt");
    std::fprintf(fs, "# etude_residu etape 3 : valeurs propres des matrices de correlation mesuree (C) et du modele (M)\n");
    std::fprintf(fs, "# colonnes : tranche  n  N  k  lambda_C  lambda_M\n");
    FILE* fm = ouvrir(dir, "moments.txt");
    std::fprintf(fm, "# etude_residu etape 3 : moments du residu reduit par noeud (m = 0 au vertex)\n");
    std::fprintf(fm, "# colonnes : tranche  n  N  m  moyenne  ecart_type  asymetrie  aplatissement_exces\n");
    FILE* fk = ouvrir(dir, "coef.txt");
    std::fprintf(fk, "# etude_residu etape 3 : coefficients des premiers modes, c_k = v_k . z / racine(lambda_k)\n");
    std::fprintf(fk, "# corr_carres_kl : correlation de c_k^2 et c_l^2 (0 si independants et gaussiens)\n");
    std::fprintf(fk, "# colonnes : tranche  n  N  k  lambda  moyenne  ecart_type  asymetrie  aplatissement_exces  corr_carres_k1  corr_carres_k2  corr_carres_k3\n");
    FILE* fd = ouvrir(dir, "modele.txt");
    std::fprintf(fd, "# etude_residu etape 3 : ecart entre correlation mesuree C et modele simple M (paires 1 <= ecart <= %d)\n", LAG);
    std::fprintf(fd, "# bord_fin_modele = %d ; bord_vertex_modele = %d ; bruit : rms de (1 - C^2) / racine(N)\n",
                 par.bord_fin_modele, par.bord_vertex_modele);
    std::fprintf(fd, "# corps : paires dont les deux noeuds sont a au moins n_fin_exclus = %d noeuds de la fin ;\n", par.n_fin_exclus);
    std::fprintf(fd, "# contrainte de charge : a_m = w_m sigma_m sd_m (w : poids de la charge, sigma : ecart-type brut du residu,\n");
    std::fprintf(fd, "#   sd : ecart-type de e au noeud) ; contrainte = a' C a / a' a : 0 si somme_m a_m z_m est la meme pour\n");
    std::fprintf(fd, "#   tous les profils (contrainte exacte), ~1 sans contrainte\n");
    std::fprintf(fd, "# colonnes : tranche  n  N  rms_ecart  rms_bruit  rapport  max_abs_ecart  i_max  j_max  lambda_min_M"
                     "  rapport_corps_M  contrainte\n");

    int n_an = 0;
    for (std::map<long, Cell>::iterator it = cells.begin(); it != cells.end(); ++it) {
        Cell& c = it->second;
        const int n = c.n, ii = c.ii;
        const bool an = (c.N >= par.n_min_cov);
        std::fprintf(fc, "%d %.2f %.2f %d %ld %d\n", ii, ei[ii], ei[ii + 1], n, c.N, an ? 1 : 0);
        if (!an) continue;
        ++n_an;
        const double N = (double)c.N;
        // moyennes, ecarts-types, moments
        std::vector<double> mu(n), sd(n);
        for (int a = 0; a < n; ++a) {
            mu[a] = c.s1[a] / N;
            const double m2 = c.s2[a] / N, m3 = c.s3[a] / N, m4 = c.s4[a] / N;
            const double v = m2 - mu[a] * mu[a];
            sd[a] = (v > 0.0) ? std::sqrt(v) : 0.0;
            const double c3 = m3 - 3.0 * mu[a] * m2 + 2.0 * mu[a] * mu[a] * mu[a];
            const double c4 = m4 - 4.0 * mu[a] * m3 + 6.0 * mu[a] * mu[a] * m2 - 3.0 * mu[a] * mu[a] * mu[a] * mu[a];
            const double sk = (v > 0.0) ? c3 / (v * sd[a]) : NaN;
            const double ku = (v > 0.0) ? c4 / (v * v) - 3.0 : NaN;
            std::fprintf(fm, "%d %d %ld %d %.5f %.5f %.5f %.5f\n", ii, n, c.N, a, mu[a], sd[a], sk, ku);
        }
        // correlation mesuree
        std::vector<double> C((size_t)n * n, 0.0);
        for (int a = 0; a < n; ++a)
            for (int b = a; b < n; ++b) {
                const double cv = c.sp[a * n + b] / N - mu[a] * mu[b];
                const double r = (sd[a] > 0.0 && sd[b] > 0.0) ? cv / (sd[a] * sd[b]) : (a == b ? 1.0 : 0.0);
                C[a * n + b] = r;
                C[b * n + a] = r;
            }
        // modele simple
        std::vector<double> Mm((size_t)n * n, 0.0);
        for (int a = 0; a < n; ++a) Mm[a * n + a] = 1.0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) {
                const int L = j - i, kf = n - 1 - j, kv = i;
                double r = 0.0;
                if (L <= LAG) {
                    if (kf < par.bord_fin_modele && kf < NB) r = Rf[(ii * NB + kf) * NL + L].rho();
                    else if (kv < par.bord_vertex_modele && kv < NB) r = Rv[(ii * NB + kv) * NL + L].rho();
                    else r = Ri[ii * NL + L].rho();
                    if (!fini(r)) r = 0.0;
                }
                Mm[i * n + j] = r;
                Mm[j * n + i] = r;
            }
        // mesure de la contrainte de charge : a_m = w_m sigma_m sd_m ; a' C a / a' a = 0 si somme_m a_m z_m est constante
        std::vector<double> av(n);
        double aa = 0.0, aCa = 0.0;
        for (int a = 0; a < n; ++a) { av[a] = (c.sa[a] / N) * sd[a]; aa += av[a] * av[a]; }
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) aCa += av[a] * C[a * n + b] * av[b];
        const double contrainte = (aa > 0.0) ? aCa / aa : NaN;
        // rapport sur le corps (les deux noeuds a au moins n_fin_exclus noeuds de la fin)
        double sm_c = 0.0, sb_c = 0.0;
        long np_c = 0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n && j - i <= LAG; ++j) {
                if (n - 1 - j < par.n_fin_exclus) continue;
                const double b = (1.0 - C[i * n + j] * C[i * n + j]) / std::sqrt(N);
                const double d1 = C[i * n + j] - Mm[i * n + j];
                sm_c += d1 * d1;
                sb_c += b * b;
                ++np_c;
            }
        const double r_corps_M = (np_c > 0 && sb_c > 0.0) ? std::sqrt(sm_c / sb_c) : NaN;
        // ecart C - M
        double se = 0.0, sb = 0.0, emax = 0.0;
        long np = 0;
        int imax = 0, jmax = 0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n && j - i <= LAG; ++j) {
                const double d = C[i * n + j] - Mm[i * n + j];
                const double b = (1.0 - C[i * n + j] * C[i * n + j]) / std::sqrt(N);
                se += d * d;
                sb += b * b;
                ++np;
                if (std::fabs(d) > emax) { emax = std::fabs(d); imax = i; jmax = j; }
            }
        // valeurs propres
        std::vector<double> wC, vC, wM, vM;
        etude_jacobi(C, n, wC, vC);
        etude_jacobi(Mm, n, wM, vM);
        const double rs = std::sqrt(se / np), rb = std::sqrt(sb / np);
        std::fprintf(fd, "%d %d %ld %.5f %.5f %.3f %.5f %d %d %.5f %.3f %.4f\n", ii, n, c.N, rs, rb, rs / rb, emax,
                     imax, jmax, wM[n - 1], r_corps_M, contrainte);
        for (int k = 0; k < n; ++k) std::fprintf(fs, "%d %d %ld %d %.6e %.6e\n", ii, n, c.N, k + 1, wC[k], wM[k]);
        ecrire_matrice(dir, "correl", ii, n, C);
        ecrire_matrice(dir, "modele", ii, n, Mm);
        // vecteurs propres (K premiers)
        {
            char nom[96];
            std::snprintf(nom, sizeof(nom), "vecteurs_t%d_n%d.txt", ii, n);
            FILE* fv = ouvrir(dir, nom);
            std::fprintf(fv, "# vecteurs propres de C, tranche %d, n = %d, N = %ld ; colonnes : m (0 = vertex)  v_1 .. v_%d\n",
                         ii, n, c.N, std::min(K, n));
            std::fprintf(fv, "# lambda =");
            for (int k = 0; k < std::min(K, n); ++k) std::fprintf(fv, " %.5g", wC[k]);
            std::fprintf(fv, "\n");
            for (int a = 0; a < n; ++a) {
                std::fprintf(fv, "%d", a);
                for (int k = 0; k < std::min(K, n); ++k) std::fprintf(fv, " %.5f", vC[a * n + k]);
                std::fprintf(fv, "\n");
            }
            std::fclose(fv);
        }
        // coefficients des K premiers modes
        const int KK = std::min(K, n);
        std::vector<double> c1(KK, 0.0), c2(KK, 0.0), c3(KK, 0.0), c4(KK, 0.0);
        std::vector<double> q12(KK * 3, 0.0);                 // sommes de c_k^2 c_l^2, l = 1, 2, 3
        std::vector<double> z(n), ck(KK);
        for (size_t r = 0; r < c.idx.size(); ++r) {
            const EtudeFrag& e = F[c.idx[r]];
            for (int a = 0; a < n; ++a) z[a] = (sd[a] > 0.0) ? (e.e[a] - mu[a]) / sd[a] : 0.0;
            for (int k = 0; k < KK; ++k) {
                double s = 0.0;
                for (int a = 0; a < n; ++a) s += vC[a * n + k] * z[a];
                ck[k] = (wC[k] > 0.0) ? s / std::sqrt(wC[k]) : 0.0;
            }
            for (int k = 0; k < KK; ++k) {
                const double x = ck[k];
                c1[k] += x; c2[k] += x * x; c3[k] += x * x * x; c4[k] += x * x * x * x;
                for (int l = 0; l < 3 && l < KK; ++l) q12[k * 3 + l] += x * x * ck[l] * ck[l];
            }
        }
        for (int k = 0; k < KK; ++k) {
            const double m1 = c1[k] / N, m2 = c2[k] / N, m3 = c3[k] / N, m4 = c4[k] / N;
            const double v = m2 - m1 * m1, s = (v > 0.0) ? std::sqrt(v) : 0.0;
            const double k3 = m3 - 3.0 * m1 * m2 + 2.0 * m1 * m1 * m1;
            const double k4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1 * m1 * m1 * m1;
            std::fprintf(fk, "%d %d %ld %d %.5g %.5f %.5f %.5f %.5f", ii, n, c.N, k + 1, wC[k], m1, s,
                         (v > 0.0) ? k3 / (v * s) : NaN, (v > 0.0) ? k4 / (v * v) - 3.0 : NaN);
            for (int l = 0; l < 3; ++l) {
                double r = NaN;
                if (l < KK) {
                    const double mk2 = c2[k] / N, ml2 = c2[l] / N;
                    const double vk = c4[k] / N - mk2 * mk2, vl = c4[l] / N - ml2 * ml2;
                    if (vk > 0.0 && vl > 0.0) r = (q12[k * 3 + l] / N - mk2 * ml2) / std::sqrt(vk * vl);
                }
                std::fprintf(fk, " %.4f", r);
            }
            std::fprintf(fk, "\n");
        }
    }
    std::fclose(fc);
    std::fclose(fs);
    std::fclose(fm);
    std::fclose(fk);
    std::fclose(fd);
    // --- forme de sigma le long de la trace, par Z : sigma brut du residu au noeud (case de x du noeud), moyenne
    //     selon la position en noeuds depuis la fin et depuis le vertex, rapportee a sigma du corps du Z
    //     (noeuds a au moins bord_fin_modele de la fin et bord_vertex_modele du vertex)
    {
        const int KB = NB;
        std::map<int, std::vector<double> > sf, sv, cf, cv;
        std::map<int, double> sc, nc;
        for (size_t i = 0; i < F.size(); ++i) {
            const EtudeFrag& e = F[i];
            if (e.e.empty() || e.incl < ei[0] || e.incl > ei[NI]) continue;
            const ZMoyenne& Mz = M.find(e.Z)->second;
            std::vector<double>& a1 = sf[e.Z];
            if (a1.empty()) { a1.assign(KB, 0.0); sv[e.Z].assign(KB, 0.0); cf[e.Z].assign(KB, 0.0); cv[e.Z].assign(KB, 0.0); }
            for (int m = 0; m < e.n; ++m) {
                if (e.b[m] < 0) continue;
                const double sg = Mz.sres[e.b[m]];
                if (!fini(sg)) continue;
                const int kf = e.n - 1 - m;
                if (kf < KB) { sf[e.Z][kf] += sg; cf[e.Z][kf] += 1.0; }
                if (m < KB) { sv[e.Z][m] += sg; cv[e.Z][m] += 1.0; }
                if (kf >= par.bord_fin_modele && m >= par.bord_vertex_modele) { sc[e.Z] += sg; nc[e.Z] += 1.0; }
            }
        }
        FILE* fsg = ouvrir(dir, "sigma_forme.txt");
        std::fprintf(fsg, "# etude_residu etape 3 : sigma brut du residu (e-/cm) selon la position en noeuds, par Z\n");
        std::fprintf(fsg, "# zone 1 : k = noeuds depuis la fin ; zone 2 : k = noeuds depuis le vertex ; sigma_corps : moyenne sur les\n");
        std::fprintf(fsg, "#   noeuds a au moins %d noeuds de la fin et %d du vertex\n", par.bord_fin_modele, par.bord_vertex_modele);
        std::fprintf(fsg, "# colonnes : Z  zone  k  n_noeuds  sigma  sigma_corps  sigma / sigma_corps\n");
        for (std::map<int, std::vector<double> >::const_iterator it = sf.begin(); it != sf.end(); ++it) {
            const int Z = it->first;
            if (!(nc[Z] > 0.0)) continue;
            const double scz = sc[Z] / nc[Z];
            for (int zone = 1; zone <= 2; ++zone)
                for (int k = 0; k < KB; ++k) {
                    const double cnt = (zone == 1) ? cf[Z][k] : cv[Z][k];
                    if (cnt < par.n_min_pt) continue;
                    const double sg = ((zone == 1) ? sf[Z][k] : sv[Z][k]) / cnt;
                    std::fprintf(fsg, "%3d %d %3d %9.0f %.5e %.5e %.5f\n", Z, zone, k, cnt, sg, scz, sg / scz);
                }
        }
        std::fclose(fsg);
    }

    // --- noeuds de fin : valeurs brutes et liens avec la reco (tous Z), par tranche (-1 : toutes)
    {
        const int KF = std::max(3, par.n_fin_exclus);
        // par (tranche, k_fin) : q, mu, dL, tail_ratio, tail_sigma, incl, keA, q du noeud voisin vers le vertex
        const int NV = 8;
        std::vector<std::vector<double> > V((size_t)(NI + 1) * KF * NV);
        for (size_t i = 0; i < F.size(); ++i) {
            const EtudeFrag& e = F[i];
            if (e.e.empty() || e.incl < ei[0] || e.incl > ei[NI]) continue;
            int ii = 0;
            while (ii < NI - 1 && e.incl >= ei[ii + 1]) ++ii;
            for (int kf = 0; kf < KF && kf + 1 < e.n; ++kf) {
                const int m = e.n - 1 - kf;
                const double val[NV] = {e.q[m], e.mun[m], e.dL, e.tail_ratio, e.tail_sigma, e.incl, e.keA, e.q[m - 1]};
                if (!fini(val[1])) continue;
                for (int w = 0; w < 2; ++w) {
                    const int t = (w == 0) ? ii : NI;
                    for (int v = 0; v < NV; ++v) V[((size_t)t * KF + kf) * NV + v].push_back(val[v]);
                }
            }
        }
        FILE* fn = ouvrir(dir, "fin_noeuds.txt");
        std::fprintf(fn, "# etude_residu etape 3 : derniers noeuds du profil (k_fin = 0 : dernier noeud), valeurs brutes q (e-/cm)\n");
        std::fprintf(fn, "# tranche = -1 : toutes ; frac_nul : q <= 0 ; mu_moy : moyenne du profil moyen au noeud ;\n");
        std::fprintf(fn, "#   corr_* : correlation de q avec dL, tail_ratio, tail_sigma, incl, KE/A, et q du noeud voisin vers le vertex\n");
        std::fprintf(fn, "# colonnes : tranche  k_fin  N  frac_nul  q_moy  mu_moy  q_10  q_50  q_90  q_99  corr_dL  corr_tail_ratio"
                         "  corr_tail_sigma  corr_incl  corr_keA  corr_voisin\n");
        for (int t = 0; t <= NI; ++t)
            for (int kf = 0; kf < KF; ++kf) {
                const std::vector<double>* v = &V[((size_t)t * KF + kf) * NV];
                const size_t nn = v[0].size();
                if (nn < 2) continue;
                long nul = 0;
                double sq = 0.0, sm = 0.0;
                for (size_t r = 0; r < nn; ++r) {
                    if (!(v[0][r] > 0.0)) ++nul;
                    sq += v[0][r];
                    sm += v[1][r];
                }
                std::vector<double> tq(v[0]);
                std::sort(tq.begin(), tq.end());
                std::fprintf(fn, "%2d %d %8ld %.4f %.5e %.5e %.5e %.5e %.5e %.5e", t == NI ? -1 : t, kf, (long)nn,
                             (double)nul / nn, sq / nn, sm / nn, centile(tq, 0.10), centile(tq, 0.50), centile(tq, 0.90),
                             centile(tq, 0.99));
                for (int w = 2; w < NV; ++w) std::fprintf(fn, " %.4f", correlation(v[0], v[w]));
                std::fprintf(fn, "\n");
            }
        std::fclose(fn);
    }

    std::printf("[etape3] %ld cellules, %d analysees (N >= %d) ; ecartes : hors bornes %ld, residu incomplet %ld ; fichiers dans %s\n",
                (long)cells.size(), n_an, par.n_min_cov, n_hors, n_incomplet, dir.c_str());
}
