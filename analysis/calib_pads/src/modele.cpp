#include "modele.hpp"
#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

static const int MAXP = 400;      // pads touches au plus par un evenement

void Sommes::init(size_t n_cel, int nc)
{
    n.assign(n_cel, 0); y.assign(n_cel, 0); poids.assign(n_cel, 0); d.assign(n_cel, 0);
    V.assign(n_cel * nc, 0);
    res2.assign(nc, 0); pred2.assign(nc, 0);
}

static void plus(std::vector<double>& a, const std::vector<double>& b)
{
    for (size_t i = 0; i < a.size(); i++) a[i] += b[i];
}

void Sommes::ajoute(const Sommes& s)
{
    plus(n, s.n); plus(y, s.y); plus(poids, s.poids); plus(d, s.d); plus(V, s.V);
    plus(res2, s.res2); plus(pred2, s.pred2);
}

Modele::Modele(const Config& c, const Detecteur& dt) : cfg(c), det(dt)
{
    K = (int)std::ceil(cfg.l_max / cfg.pas_noeud - 1e-9) + 1;
    NU = cfg.n_inclinaison;
    if (2 * K + 3 > 512) arret("trop de noeuds : augmenter pas_noeud");
    n_pads = (int)det.x.size();
    // liste des pads a moins de 5 sigma de chaque case de la grille
    double sig = std::sqrt(det.DT_kg * det.DT_kg * det.dkg + det.DT_ga * det.DT_ga * det.dga);
    pas_g = 0.1;
    bord = 11.0;
    ng = (int)(2 * bord / pas_g);
    double portee = det.demi + 5 * sig + 0.5 * pas_g;
    voisins.resize((size_t)ng * ng);
    for (int p = 0; p < n_pads; p++)
        for (int i = 0; i < ng; i++) {
            double gx = -bord + (i + 0.5) * pas_g;
            if (std::fabs(gx - det.x[p]) > portee) continue;
            for (int j = 0; j < ng; j++) {
                double gy = -bord + (j + 0.5) * pas_g;
                if (std::fabs(gy - det.y[p]) <= portee) voisins[(size_t)i * ng + j].push_back(p);
            }
        }
}

// Integrale de la gaussienne reduite de -infini a t, lue dans une table (pas 0.002, erreur < 2e-7)
struct TableGauss {
    std::vector<double> v;
    TableGauss() : v(6002)
    {
        for (int i = 0; i < 6002; i++) v[i] = 0.5 * std::erfc(-(-6.0 + 0.002 * i) * 0.70710678118654752);
    }
    double operator()(double t) const
    {
        if (t <= -6) return 0;
        if (t >= 6) return 1;
        double a = (t + 6) * 500;
        int i = (int)a;
        return v[i] + (a - i) * (v[i + 1] - v[i]);
    }
};
static const TableGauss gauss;

// Fraction d'un nuage gaussien (centre x, largeur s) dans [c - a, c + a]
static double fraction(double x, double c, double a, double s)
{
    return gauss((c + a - x) / s) - gauss((c - a - x) / s);
}

void Modele::traite(const Donnees& D, const Evenement& E, const Parametres& P, bool premiere, Sommes& S,
                    std::vector<int>& place, std::vector<double>& H) const
{
    const int nc = 2 * K;
    // charge mesuree, corrigee des k courants, de chaque demi-plan : fragment de plus grande charge = classe 0
    double tot[2] = {0, 0};
    for (long i = E.debut; i < E.debut + E.n; i++) {
        int p = D.pid[i];
        tot[det.y[p] > 0 ? 0 : 1] += D.q[i] * std::exp(P.lnk[p]);
    }
    int classe[2];
    classe[0] = tot[0] >= tot[1] ? 0 : 1;
    classe[1] = 1 - classe[0];

    // longueur de trace vue par chaque pad, repartie sur les noeuds du profil, diffusion comprise
    int liste[MAXP], nl = 0;
    double L[MAXP][2], dist[MAXP], lmoy[MAXP];
    for (int k = 0; k < 2; k++) {
        for (double l = 0.5 * cfg.pas_trace; l < cfg.l_max; l += cfg.pas_trace) {
            double x = E.v[0] + l * E.u[k][0], y = E.v[1] + l * E.u[k][1], z = E.v[2] + l * E.u[k][2];
            int i = (int)std::floor((x + bord) / pas_g), j = (int)std::floor((y + bord) / pas_g);
            if (i < 0 || j < 0 || i >= ng || j >= ng || z < 0 || z > det.dkg) break;
            double d = det.dkg - z;                        // distance de derive jusqu'a la grille
            double s = std::sqrt(det.DT_kg * det.DT_kg * d + det.DT_ga * det.DT_ga * det.dga);
            double t = l / cfg.pas_noeud;
            int m = (int)t;
            t -= m;
            const std::vector<int>& vs = voisins[(size_t)i * ng + j];
            for (size_t v = 0; v < vs.size(); v++) {
                int p = vs[v];
                double w = fraction(x, det.x[p], det.demi, s) * cfg.pas_trace;
                if (w < 1e-7) continue;
                w *= fraction(y, det.y[p], det.demi, s);
                if (w < 1e-7) continue;
                int q = place[p];
                if (q < 0) {
                    if (nl == MAXP) continue;
                    q = place[p] = nl;
                    liste[nl] = p;
                    L[nl][0] = L[nl][1] = dist[nl] = lmoy[nl] = 0;
                    std::fill(H.begin() + (size_t)nl * nc, H.begin() + (size_t)(nl + 1) * nc, 0.0);
                    nl++;
                }
                double* h = &H[(size_t)q * nc + classe[k] * K];
                h[m] += w * (1 - t);
                h[m + 1] += w * t;
                L[q][k] += w;
                dist[q] += w * d;
                lmoy[q] += w * l;
            }
        }
    }

    // charge mesuree par pad (0 pour un pad non lu)
    double mes[MAXP];
    for (int q = 0; q < nl; q++) mes[q] = 0;
    for (long i = E.debut; i < E.debut + E.n; i++)
        if (place[D.pid[i]] >= 0) mes[place[D.pid[i]]] = D.q[i];

    for (int q = 0; q < nl; q++) {
        int p = liste[q];
        place[p] = -1;                                      // remis a zero pour l'evenement suivant
        double lt = L[q][0] + L[q][1];
        int k = L[q][0] >= L[q][1] ? 0 : 1;                 // fragment dominant sur ce pad
        const double* h = &H[(size_t)q * nc];
        double vrai = 0;
        for (int m = 0; m < nc; m++) vrai += P.c[m] * h[m];
        if (premiere) { if (lt < 0.1) continue; }
        else if (vrai < cfg.charge_min) continue;           // coupure sur la charge PREDITE, jamais sur la mesure
        int b = (int)((E.u[k][2] + 1) * 0.5 * NU);
        if (b < 0) b = 0;
        if (b >= NU) b = NU - 1;
        int cl = classe[k];
        int il = std::min(K - 1, (int)(lmoy[q] / lt / cfg.pas_noeud));
        double d = dist[q] / lt;
        double pred = vrai * std::exp(P.f[b] - P.att * (d - 0.5 * det.dkg) - P.lnk[p]);
        size_t cel = ((size_t)p * NU + b) * 2 + cl;
        S.n[cel] += 1;
        S.y[cel] += mes[q];
        S.d[cel] += d;
        S.poids[cel] += premiere ? 0.1 * lt * lt : P.var[cl * K + il] * pred * pred;
        for (int m = 0; m < nc; m++) S.V[cel * nc + m] += h[m];
        if (!premiere) {
            S.res2[cl * K + il] += (mes[q] - pred) * (mes[q] - pred);
            S.pred2[cl * K + il] += pred * pred;
        }
    }
}

Sommes Modele::parcourt(const Donnees& D, const Parametres& P, bool premiere) const
{
    Sommes total;
    total.init(n_cellules(), 2 * K);
    #pragma omp parallel num_threads(cfg.n_threads)
    {
        Sommes S;
        S.init(n_cellules(), 2 * K);
        std::vector<int> place(n_pads, -1);
        std::vector<double> H((size_t)MAXP * 2 * K);
        #pragma omp for schedule(static)
        for (long e = 0; e < (long)D.evt.size(); e++) traite(D, D.evt[e], P, premiere, S, place, H);
        #pragma omp critical
        total.ajoute(S);
    }
    return total;
}
