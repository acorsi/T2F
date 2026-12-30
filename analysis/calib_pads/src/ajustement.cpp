// Ajustement global : un k par pad, deux profils moyens, une correction par inclinaison, un attachement.
// Moindres carres iteres (Gauss-Newton) sur les sommes par cellule (pad, tranche de uz, classe).
#include "ajustement.hpp"
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <iostream>

// Cholesky en place de A (n x n, ligne par ligne) : A = G G^T, G dans le triangle inferieur
static void cholesky(std::vector<double>& A, int n)
{
    for (int j = 0; j < n; j++) {
        double* aj = &A[(size_t)j * n];
        double s = aj[j];
        for (int k = 0; k < j; k++) s -= aj[k] * aj[k];
        if (!(s > 0)) arret("matrice non definie positive : pas assez de donnees ?");
        double g = std::sqrt(s);
        aj[j] = g;
        #pragma omp parallel for schedule(static)
        for (int i = j + 1; i < n; i++) {
            double* ai = &A[(size_t)i * n];
            double t = ai[j];
            for (int k = 0; k < j; k++) t -= ai[k] * aj[k];
            ai[j] = t / g;
        }
    }
}

static void resout(const std::vector<double>& G, int n, std::vector<double>& b)
{
    for (int i = 0; i < n; i++) {
        const double* g = &G[(size_t)i * n];
        double s = b[i];
        for (int k = 0; k < i; k++) s -= g[k] * b[k];
        b[i] = s / g[i];
    }
    for (int i = n - 1; i >= 0; i--) {
        b[i] /= G[(size_t)i * n + i];
        const double* g = &G[(size_t)i * n];
        for (int k = 0; k < i; k++) b[k] -= g[k] * b[i];
    }
}

// Une resolution complete a sommes fixees. profils_seuls : depart, on n'ajuste que les profils avec k = 1
static void ajuste_sommes(const Config& cfg, const Modele& mod, const Sommes& S, Resultat& R, bool profils_seuls, bool erreurs)
{
    const int K = mod.K, NU = mod.NU, np = mod.n_pads, nc = 2 * K;
    Parametres& P = R.par;
    R.coups.assign(np, 0);
    R.calibre.assign(np, 0);
    for (size_t c = 0; c < mod.n_cellules(); c++) R.coups[c / (2 * NU)] += S.n[c];
    std::vector<int> ip(np, -1);
    int n = 0;
    for (int p = 0; p < np; p++)
        if (R.coups[p] >= cfg.traversees_min) { ip[p] = n++; R.calibre[p] = 1; }
    if (n < 2) arret("aucun pad assez touche (voir traversees_min)");
    // rangement des inconnues : ln k (n), profils (nc, relatifs a l'echelle c0), f (NU), attachement (1)
    const int N = n + nc + NU + 1;

    std::vector<size_t> cel;
    for (size_t c = 0; c < mod.n_cellules(); c++)
        if (S.n[c] >= 3 && ip[c / (2 * NU)] >= 0 && S.poids[c] > 0) cel.push_back(c);

    double c0 = 1;
    for (int m = 0; m < nc; m++) c0 = std::max(c0, P.c[m]);
    if (profils_seuls) c0 = 2e5;

    const int n_it = profils_seuls ? 1 : 12;
    std::vector<double> A, b;
    for (int it = 0; it <= n_it; it++) {
        A.assign((size_t)N * N, 0);
        b.assign(N, 0);
        for (size_t i = 0; i < cel.size(); i++) {
            size_t c = cel[i];
            int p = (int)(c / (2 * NU)), u = (int)(c / 2 % NU);
            const double* v = &S.V[c * nc];
            double d = S.d[c] / S.n[c] - 0.5 * mod.derive();
            double e = std::exp(P.f[u] - P.att * d - P.lnk[p]);
            double pred = 0;
            for (int m = 0; m < nc; m++) pred += P.c[m] * v[m];
            pred *= e;
            double w = 1.0 / S.poids[c];
            if (profils_seuls) w = 1.0 / (S.poids[c] * c0 * c0);
            double res = S.y[c] - pred;
            // derivees non nulles de cette cellule
            int id[512];
            double g[512];
            int ng = 0;
            if (!profils_seuls) { id[ng] = ip[p]; g[ng++] = -pred; }
            for (int m = 0; m < nc; m++) if (v[m] > 0) { id[ng] = n + m; g[ng++] = c0 * v[m] * e; }
            if (!profils_seuls && cfg.ajuste_inclinaison) { id[ng] = n + nc + u; g[ng++] = pred; }
            if (!profils_seuls && cfg.ajuste_attachement) { id[ng] = n + nc + NU; g[ng++] = -d * pred; }
            for (int a = 0; a < ng; a++) {
                b[id[a]] += w * g[a] * res;
                for (int q = 0; q <= a; q++) {
                    int i1 = std::max(id[a], id[q]), i2 = std::min(id[a], id[q]);
                    A[(size_t)i1 * N + i2] += w * g[a] * g[q];
                }
            }
        }
        // directions que les donnees ne fixent pas : moyenne des ln k = 0 et moyenne des f = 0
        double ech = 0;
        for (int i = 0; i < n; i++) ech += A[(size_t)i * N + i];
        ech = ech > 0 ? ech / n : 1;
        double sk = 0, sf = 0;
        for (int p = 0; p < np; p++) if (ip[p] >= 0) sk += P.lnk[p];
        for (int u = 0; u < NU; u++) sf += P.f[u];
        for (int i = 0; i < n; i++) {
            b[i] -= ech * sk / n;
            for (int j = 0; j <= i; j++) A[(size_t)i * N + j] += ech / n;
        }
        for (int i = 0; i < NU; i++) {
            b[n + nc + i] -= ech * sf / NU;
            for (int j = 0; j <= i; j++) A[(size_t)(n + nc + i) * N + n + nc + j] += ech / NU;
        }
        // contrainte lache sur les k (k = 1 a prior_k pres : le pulseur les connait deja bien mieux)
        double wk = 1.0 / (cfg.prior_k * cfg.prior_k);
        for (int p = 0; p < np; p++) if (ip[p] >= 0 && !profils_seuls) {
            A[(size_t)ip[p] * N + ip[p]] += wk;
            b[ip[p]] -= wk * P.lnk[p];
        }
        // lissage des profils : derivee seconde (en unites de c0) de l'ordre de lissage au plus
        double wl = 1.0 / (cfg.lissage * cfg.lissage);
        for (int cl = 0; cl < 2; cl++)
            for (int m = 1; m + 1 < K; m++) {
                int i0 = n + cl * K + m;
                const int j[3] = {i0 - 1, i0, i0 + 1};
                const double h[3] = {1, -2, 1};
                double cou = (P.c[cl * K + m - 1] - 2 * P.c[cl * K + m] + P.c[cl * K + m + 1]) / c0;
                for (int a = 0; a < 3; a++) {
                    b[j[a]] -= wl * h[a] * cou;
                    for (int q = 0; q <= a; q++) A[(size_t)j[a] * N + j[q]] += wl * h[a] * h[q];
                }
            }
        // noeuds au-dela de la fin des traces : imposes a 0 (sinon le lissage les extrapole au hasard)
        for (int cl = 0; cl < 2; cl++)
            for (int m = P.fin[cl]; m < K; m++) {
                int i0 = n + cl * K + m;
                for (int j = 0; j < i0; j++) A[(size_t)i0 * N + j] = 0;
                for (int j = i0 + 1; j < N; j++) A[(size_t)j * N + i0] = 0;
                A[(size_t)i0 * N + i0] = 1;
                b[i0] = 0;
            }
        // inconnues sans donnees (noeuds au-dela des traces, tranches de uz vides) : laissees a leur valeur
        for (int i = 0; i < N; i++) A[(size_t)i * N + i] += 1e-7 * A[(size_t)i * N + i] + 1e-6 * (i < n + nc ? 1.0 : ech * 1e-6) + 1e-30;
        cholesky(A, N);
        if (it == n_it) break;                 // derniere boucle : seulement la matrice, pour les erreurs
        resout(A, N, b);
        double maxi = 0;
        for (int p = 0; p < np; p++) if (ip[p] >= 0) {
            double s = std::max(-0.3, std::min(0.3, b[ip[p]]));
            P.lnk[p] += s;
            maxi = std::max(maxi, std::fabs(s));
        }
        for (int m = 0; m < nc; m++) P.c[m] = std::max(0.0, P.c[m] + c0 * b[n + m]);
        for (int u = 0; u < NU; u++) P.f[u] += b[n + nc + u];
        P.att += b[n + nc + NU];
        if (!profils_seuls && maxi < 1e-7) it = n_it - 1;
        if (profils_seuls) break;
    }
    if (erreurs) {
        R.err.assign(np, 0);
        #pragma omp parallel for schedule(dynamic, 8)
        for (int p = 0; p < np; p++) if (ip[p] >= 0) {
            std::vector<double> e(N, 0.0);
            e[ip[p]] = 1;
            resout(A, N, e);
            R.err[p] = std::sqrt(e[ip[p]]);
            if (R.err[p] > cfg.erreur_max) R.calibre[p] = 0;
        }
    }
}

// Fin des traces, mesuree sur les profils de la passe 0, ou aucun pad n'est ecarte d'apres sa charge :
// premier noeud apres le maximum ou le profil passe sous 1 % du maximum. Au-dela : 0.
static void trouve_fin(const Config& cfg, int K, Parametres& P)
{
    for (int cl = 0; cl < 2; cl++) {
        double* c = &P.c[cl * K];
        int im = 0;
        for (int m = 1; m < K; m++) if (c[m] > c[im]) im = m;
        int m = im;
        while (m < K && c[m] > 0.01 * c[im]) m++;
        P.fin[cl] = m;
        for (; m < K; m++) c[m] = 0;
        std::printf("fin du profil %s charge : %.2f cm\n", cl == 0 ? "de plus grande" : "de plus petite", P.fin[cl] * cfg.pas_noeud);
    }
}

Resultat ajuste(const Config& cfg, const Modele& mod, const Donnees& D)
{
    Resultat R;
    R.par.lnk.assign(mod.n_pads, 0);
    R.par.c.assign(2 * mod.K, 0);
    R.par.f.assign(mod.NU, 0);
    R.par.att = 0;
    R.par.fin[0] = R.par.fin[1] = mod.K;
    R.par.var.assign(2 * mod.K, 0.05);
    R.err.assign(mod.n_pads, 0);
    for (int pass = 0; pass < cfg.n_passes; pass++) {
        std::vector<double> avant = R.par.lnk;
        Sommes S = mod.parcourt(D, R.par, pass == 0);
        ajuste_sommes(cfg, mod, S, R, pass == 0, pass == cfg.n_passes - 1);
        if (pass == 0) trouve_fin(cfg, mod.K, R.par);
        // variance relative de la charge a l donne, mesuree sur les ecarts au modele
        for (size_t i = 0; pass > 0 && i < S.res2.size(); i++)
            if (S.pred2[i] > 0) R.par.var[i] = std::max(1e-4, S.res2[i] / S.pred2[i]);
        double ecart = 0;
        int nb = 0;
        for (int p = 0; p < mod.n_pads; p++) if (R.calibre[p]) {
            ecart += (R.par.lnk[p] - avant[p]) * (R.par.lnk[p] - avant[p]);
            nb++;
        }
        std::printf("passe %d : %d pads calibres, variation rms des k %.4f %%\n", pass, nb, 100 * std::sqrt(ecart / nb));
        std::fflush(stdout);
    }
    return R;
}
