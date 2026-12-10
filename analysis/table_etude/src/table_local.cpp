// table_local.cpp : voir table_local.hpp
#include "table_local.hpp"
#include "commun.hpp"
#include "noise_check.hpp"
#include "stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

void design_filter(const std::vector<double>& rho, int K, std::vector<double>& h, std::vector<double>& rho_h)
{
    const int L = (int)rho.size() - 1;
    h.assign(2 * K + 1, 0.0);
    rho_h.assign(L + 1, 0.0);
    bool valid = (L >= 1);
    for (int k = 1; k <= L; ++k)
        if (!(rho[k] == rho[k])) valid = false;          // NaN
    if (!valid) {
        h[K] = 1.0;
        rho_h[0] = 1.0;
        return;
    }
    const int NF = 4096;
    const double two_pi = 6.283185307179586;
    std::vector<double> H(NF);
    for (int n = 0; n < NF; ++n) {
        const double f = (double)n / NF;
        double S = 1.0;
        for (int k = 1; k <= L; ++k) S += 2.0 * rho[k] * std::cos(two_pi * f * k);
        H[n] = (S > 0.0) ? std::sqrt(S) : 0.0;
    }
    for (int k = 0; k <= K; ++k) {
        double s = 0.0;
        for (int n = 0; n < NF; ++n) s += H[n] * std::cos(two_pi * (double)n / NF * k);
        h[K + k] = s / NF;
        h[K - k] = s / NF;
    }
    double s2 = 0.0;
    for (int j = 0; j <= 2 * K; ++j) s2 += h[j] * h[j];
    if (s2 > 0.0)
        for (int j = 0; j <= 2 * K; ++j) h[j] /= std::sqrt(s2);
    for (int k = 0; k <= L; ++k) {
        double s = 0.0;
        for (int j = 0; j + k <= 2 * K; ++j) s += h[j] * h[j + k];
        rho_h[k] = s;
    }
}

namespace {

// droite des moindres carres y = a + b x ; false (a et b inchanges) s'il y a moins de 2 points ou si tous les x
// sont egaux
bool linear_fit(const std::vector<double>& x, const std::vector<double>& y, double& a, double& b)
{
    const size_t n = x.size();
    if (n < 2 || y.size() != n) return false;
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
    mx /= n;
    my /= n;
    double sxx = 0.0, sxy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sxx += (x[i] - mx) * (x[i] - mx);
        sxy += (x[i] - mx) * (y[i] - my);
    }
    if (!(sxx > 0.0)) return false;
    b = sxy / sxx;
    a = my - b * mx;
    return true;
}

// table complete : points mesures (0 .. Gd-1) puis extrapolation cote vertex (ne points : q lineaire sur les n_fit
// derniers points, borne a 0 ; sigma constant)
void extend_table(const std::vector<double>& xg, size_t Gd, const std::vector<double>& q, const std::vector<double>& sl,
                  size_t ne, double dx, int n_fit, std::vector<double>& xt, std::vector<double>& qt, std::vector<double>& st)
{
    xt.assign(xg.begin(), xg.begin() + Gd);
    qt.assign(q.begin(), q.begin() + Gd);
    st.assign(sl.begin(), sl.begin() + Gd);
    if (ne == 0) return;
    const size_t nf = ((size_t)n_fit < Gd) ? (size_t)n_fit : Gd;
    std::vector<double> fx(xg.begin() + (Gd - nf), xg.begin() + Gd);
    std::vector<double> fy(q.begin() + (Gd - nf), q.begin() + Gd);
    double a = q[Gd - 1], b = 0.0;
    if (!linear_fit(fx, fy, a, b)) { a = q[Gd - 1]; b = 0.0; }
    double s = 0.0;
    for (size_t g = Gd - nf; g < Gd; ++g) s += sl[g];
    s /= (double)nf;
    for (size_t j = 1; j <= ne; ++j) {
        const double xe = xg[Gd - 1] + (double)j * dx;
        double qe = a + b * xe;
        if (qe < 0.0) qe = 0.0;
        xt.push_back(xe);
        qt.push_back(qe);
        st.push_back(s);
    }
}

// support du profil moyen : q_moy est mis a 0 sur tous les points qui precedent (cote fin de trace) le dernier zero
// avant le maximum, ce qui retire les valeurs isolees au-dela de la fin ; sigma_loc = 0 partout ou q_moy = 0.
// Renvoie l'indice du dernier zero avant le support (-1 si q_moy > 0 des le debut de la table) : point de depart
// de la fin des profils generes (x_fin), ensuite calibree sur le nombre de noeuds par profil.
long clean_support(std::vector<double>& qt, std::vector<double>& st)
{
    const size_t n = qt.size();
    if (n == 0) return -1;
    size_t jmax = 0;
    for (size_t j = 1; j < n; ++j)
        if (qt[j] > qt[jmax]) jmax = j;
    size_t j = jmax;
    while (j > 0 && qt[j] > 0.0) --j;
    long jz = -1;
    if (qt[j] <= 0.0) {
        for (size_t k = 0; k <= j; ++k) qt[k] = 0.0;
        jz = (long)j;
    }
    for (size_t k = 0; k < n; ++k)
        if (!(qt[k] > 0.0)) { qt[k] = 0.0; st[k] = 0.0; }
    return jz;
}

// parametres de generation
struct GenParams {
    std::vector<double> xt, qt, st;       // table : x, q_moy, sigma_loc
    double sd, gm, sg, cdg;               // decalage (mm), echelle (moyenne, sigma), correlation
    double x_fin;                         // fin des profils : noeuds tant que x_m - decalage > x_fin (cm/u)
    std::vector<double> h;                // filtre (2K + 1)
    // format 4 (partie commune) ; cm = 0 : format 3
    const CommunModel* cm;
    double vtx_fac[3];                    // facteurs de variance aux noeuds 0, 1, 2 (par Z)
    double kappa;                         // coupe de la fin au seuil kappa x q_thr (par Z, calibre sur la mediane)
    double sig_end_mm;                    // dispersion supplementaire de la fin (mm), par Z
    double lam_mm;                        // pente de la fin : deplacement (mm) pour ln(seuil) qui varie de 1
    std::vector<std::vector<double> > hcell;   // filtres par case (tranche d'inclinaison x tranche de psi)
    std::vector<std::vector<double> > mcell;   // par case : matrice 3 x 3 appliquee au bruit des noeuds 0, 1, 2
    GenParams() : sd(0), gm(1), sg(0), cdg(0), x_fin(0), cm(0), kappa(1.0), sig_end_mm(0.0), lam_mm(1.0) { vtx_fac[0] = vtx_fac[1] = vtx_fac[2] = 1.0; }
};

// pente de la fin de q_moy au niveau qc : distance (mm) entre les points ou q_moy atteint qc exp(-1/2) et
// qc exp(1/2), cote fin (premiers points de la table) ; 10 A_moy (cm/u -> mm). Bornee a [0.2, 20] mm.
double tail_slope_mm(const std::vector<double>& xt, const std::vector<double>& qt, double qc, double A_moy)
{
    const double lo = qc * std::exp(-0.5), hi = qc * std::exp(0.5);
    double x1 = 0.0, x2 = 0.0;
    bool f1 = false, f2 = false;
    for (size_t i = 1; i < qt.size(); ++i) {
        if (!f1 && qt[i] >= lo) {
            const double f = (qt[i] > qt[i - 1]) ? (lo - qt[i - 1]) / (qt[i] - qt[i - 1]) : 1.0;
            x1 = xt[i - 1] + f * (xt[i] - xt[i - 1]);
            f1 = true;
        }
        if (!f2 && qt[i] >= hi) {
            const double f = (qt[i] > qt[i - 1]) ? (hi - qt[i - 1]) / (qt[i] - qt[i - 1]) : 1.0;
            x2 = xt[i - 1] + f * (xt[i] - xt[i - 1]);
            f2 = true;
        }
    }
    double l = (f1 && f2) ? 10.0 * A_moy * (x2 - x1) : 1.0;
    if (!(l > 0.2)) l = 0.2;
    if (l > 20.0) l = 20.0;
    return l;
}

// Cholesky d'une matrice 3 x 3 symetrique (A[3 i + j]) ; false si elle n'est pas definie positive
bool chol3(const double A[9], double L[9])
{
    for (int k = 0; k < 9; ++k) L[k] = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = A[3 * i + j];
            for (int k = 0; k < j; ++k) s -= L[3 * i + k] * L[3 * j + k];
            if (i == j) {
                if (!(s > 1.0e-9)) return false;
                L[3 * i + i] = std::sqrt(s);
            } else {
                L[3 * i + j] = s / L[3 * j + j];
            }
        }
    return true;
}

// bloc vertex : le bruit filtre des noeuds 0, 1, 2 a la correlation R_g du filtre h (r1 = rho_h1 entre voisins,
// r2 = rho_h2 a deux noeuds) ; on veut R_t = R_g + D (D : ecarts des correlations 01, 12, 02, calibres par Z).
// Matrice Mx = L_t L_g^-1 (L : Cholesky) : Mx b a la correlation R_t et des variances unite.
// Correlations visees bornees a +- cmax. R_t est definie positive si et seulement si c02 est dans
// ]c01 c12 - w, c01 c12 + w[, w = racine((1 - c01^2)(1 - c12^2)) : sinon c02 seul est ramene a c01 c12 +- 0.95 w
// (les correlations voisines 01 et 12 sont gardees). Renvoie des drapeaux : 1, 2, 4 = correlation 01, 12, 02
// bornee ; 8 = c02 ramenee ; 16 = R_g ou R_t non definie positive (identite).
int vertex_transform(const std::vector<double>& h, const double D[3], double cmax, std::vector<double>& Mx,
                     double& r1, double& r2)
{
    Mx.assign(9, 0.0);
    Mx[0] = Mx[4] = Mx[8] = 1.0;
    r1 = 0.0;
    r2 = 0.0;
    const size_t n = h.size();
    for (size_t j = 0; j + 1 < n; ++j) r1 += h[j] * h[j + 1];
    for (size_t j = 0; j + 2 < n; ++j) r2 += h[j] * h[j + 2];
    const double Rg[9] = {1.0, r1, r2, r1, 1.0, r1, r2, r1, 1.0};
    double Lg[9], Lt[9];
    if (!chol3(Rg, Lg)) return 16;
    int flags = 0;
    double c[3] = {r1 + D[0], r1 + D[1], r2 + D[2]};
    for (int p = 0; p < 3; ++p) {
        if (c[p] > cmax) { c[p] = cmax; flags |= (1 << p); }
        if (c[p] < -cmax) { c[p] = -cmax; flags |= (1 << p); }
    }
    const double mid = c[0] * c[1];
    const double w = 0.95 * std::sqrt((1.0 - c[0] * c[0]) * (1.0 - c[1] * c[1]));
    if (c[2] > mid + w) { c[2] = mid + w; flags |= 8; }
    if (c[2] < mid - w) { c[2] = mid - w; flags |= 8; }
    const double Rt[9] = {1.0, c[0], c[2], c[0], 1.0, c[1], c[2], c[1], 1.0};
    if (!chol3(Rt, Lt)) return flags | 16;
    // inverse de Lg (triangulaire inferieure)
    double Li[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        Li[3 * i + i] = 1.0 / Lg[3 * i + i];
        for (int j = 0; j < i; ++j) {
            double s = 0.0;
            for (int k = j; k < i; ++k) s += Lg[3 * i + k] * Li[3 * k + j];
            Li[3 * i + j] = -s / Lg[3 * i + i];
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += Lt[3 * i + k] * Li[3 * k + j];
            Mx[3 * i + j] = s;
        }
    return flags;
}

// diagnostic du bloc vertex : moyennes sur les cases (incl, psi) ponderees par le nombre de profils de la case
struct VtxDiag {
    double w;              // poids total (profils)
    double r1, r2;         // rho_h1, rho_h2 du filtre (moyennes)
    double borne[3];       // fraction des profils dont la case a la correlation 01, 12, 02 bornee a +- cmax
    double proj;           // fraction dont la case a c02 ramenee dans le domaine defini positif
    double ident;          // fraction dont la case est laissee a l'identite
    VtxDiag() : w(0), r1(0), r2(0), proj(0), ident(0) { borne[0] = borne[1] = borne[2] = 0.0; }
};

// filtres par case : rho_entree du Z + rho_f(incl) + rho_g(psi) aux centres des tranches ; wcell (poids des cases,
// facultatif) et vd : diagnostic du bloc vertex
void cell_filters(const std::vector<double>& rho_in, int K, const CommunModel& m, const double D[3], double cmax,
                  std::vector<std::vector<double> >& hcell, std::vector<std::vector<double> >& mcell,
                  const std::vector<double>* wcell = 0, VtxDiag* vd = 0)
{
    const int L = (int)rho_in.size() - 1;
    const size_t ni = m.incl_c.size(), np = m.psi_c.size();
    hcell.assign(ni * np, std::vector<double>());
    mcell.assign(ni * np, std::vector<double>());
    std::vector<double> rho(rho_in), rho_h;
    if (vd) *vd = VtxDiag();
    for (size_t i = 0; i < ni; ++i)
        for (size_t j = 0; j < np; ++j) {
            for (int k = 1; k <= L; ++k) {
                rho[k] = rho_in[k];
                if (k <= m.L) rho[k] += m.rho_f[k - 1][i] + m.rho_g[k - 1][j];
            }
            design_filter(rho, K, hcell[i * np + j], rho_h);
            double r1 = 0.0, r2 = 0.0;
            const int fl = vertex_transform(hcell[i * np + j], D, cmax, mcell[i * np + j], r1, r2);
            if (vd && wcell && (*wcell)[i * np + j] > 0.0) {
                const double wc = (*wcell)[i * np + j];
                vd->w += wc;
                vd->r1 += wc * r1;
                vd->r2 += wc * r2;
                for (int p = 0; p < 3; ++p) if (fl & (1 << p)) vd->borne[p] += wc;
                if (fl & 8) vd->proj += wc;
                if (fl & 16) vd->ident += wc;
            }
        }
    if (vd && vd->w > 0.0) {
        vd->r1 /= vd->w; vd->r2 /= vd->w;
        for (int p = 0; p < 3; ++p) vd->borne[p] /= vd->w;
        vd->proj /= vd->w; vd->ident /= vd->w;
    }
}

// un profil genere aux noeuds (noeud 0 au vertex) pour un fragment de masse A et d'integrale par nucleon c (e-/u),
// remis a l'echelle pour que son integrale vaille exactement c A ;
// renvoie false si c depasse l'integrale de la table (le profil est alors construit depuis la fin de la table)
bool gen_profile(int A, double c, const Angles& an, const GenParams& P, double delta, std::mt19937& rng,
                 std::vector<double>& out)
{
    std::normal_distribution<double> nd(0.0, 1.0);
    const double z1 = nd(rng), z2 = nd(rng);
    const double dmm = P.sd * z1;
    double rc = 1.0 - P.cdg * P.cdg;
    if (rc < 0.0) rc = 0.0;
    const double g = P.gm + P.sg * (P.cdg * z1 + std::sqrt(rc) * z2);
    const double sh = dmm / (10.0 * A);
    // profil moyen tire, lineaire entre les points xt + sh : integrale cumulee exacte et depart x_d
    const size_t nt = P.xt.size();
    std::vector<double> xs(nt), qs(nt), I;
    for (size_t k = 0; k < nt; ++k) { xs[k] = P.xt[k] + sh; qs[k] = g * P.qt[k]; }
    cumulative(xs, qs, I);
    double xd = xs[nt - 1];
    const bool inside = anchor_position(xs, qs, I, c, xd);
    if (!inside) xd = xs[nt - 1];
    const double dxn = delta / A;
    // format 4 : seuil de coupe de la fin propre au profil (deplacement e_mm de la fin), facteurs d'angle sur
    // sigma_loc et au vertex, filtre de la case (incl, psi)
    const bool v4 = (P.cm != 0);
    double kap = 1.0, sfac = 1.0, vfac = 1.0, q_stop = -1.0;
    const std::vector<double>* hp = &P.h;
    const std::vector<double>* mp = 0;
    if (v4) {
        const CommunModel& cm = *P.cm;
        const double z3 = nd(rng);
        const double e_mm = eval_fg(cm.incl_c, cm.fin_f, cm.psi_c, cm.fin_g, an.incl, an.psi) + P.sig_end_mm * z3;
        // fin plus loin (e_mm > 0) : seuil plus bas ; ln(seuil) varie de -e_mm / lam_mm
        double r = -e_mm / P.lam_mm;
        if (r > 1.5) r = 1.5;
        if (r < -1.5) r = -1.5;
        kap = P.kappa * std::exp(r);
        // les noeuds ne sont generes que tant que le profil moyen depasse le quart du seuil de coupe : au-dela, la
        // fin est remplacee par le motif, et le bruit sur une longue queue de faibles valeurs ne doit pas creer de
        // noeud allume isole
        q_stop = 0.25 * kap * q_threshold(cm, an);
        double fs = 1.0 + eval_fg(cm.incl_c, cm.sig_f, cm.psi_c, cm.sig_g, an.incl, an.psi);
        if (fs < 0.1) fs = 0.1;
        sfac = std::sqrt(fs);
        double fv = 1.0 + eval_fg(cm.incl_c, cm.vtx_f, cm.psi_c, cm.vtx_g, an.incl, an.psi);
        if (fv < 0.1) fv = 0.1;
        vfac = fv;
        const size_t ic = (size_t)nearest_index(cm.incl_c, an.incl) * cm.psi_c.size() + nearest_index(cm.psi_c, an.psi);
        hp = &P.hcell[ic];
        mp = &P.mcell[ic];
    }
    const std::vector<double>& hf = *hp;
    const int M = (int)std::floor((xd - xs[0]) / dxn) + 1;
    const int K = ((int)hf.size() - 1) / 2;
    std::vector<double> w(M + 2 * K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = nd(rng);
    // bruit filtre des noeuds 0 a 2 ; format 4 : transforme par la matrice du bloc vertex
    double bv[3] = {0.0, 0.0, 0.0};
    for (int m = 0; m < 3 && m < M; ++m)
        for (int j = 0; j <= 2 * K; ++j) bv[m] += hf[j] * w[m + 2 * K - j];
    if (mp && M >= 3) {
        const std::vector<double>& Mx = *mp;
        const double b0 = bv[0], b1 = bv[1], b2 = bv[2];
        for (int i = 0; i < 3; ++i) bv[i] = Mx[3 * i] * b0 + Mx[3 * i + 1] * b1 + Mx[3 * i + 2] * b2;
    }
    out.assign(M > 0 ? M : 0, 0.0);
    int M_keep = 0;
    for (int m = 0; m < M; ++m) {
        const double xm = xd - m * dxn;
        const double y = xm - sh;                   // abscisse lue dans la table
        const double mean = (y < P.xt[0]) ? 0.0 : g * interp_at(P.xt, P.qt, nt, y);
        // fin du profil : pas de noeud au-dela de x_fin (decale comme le profil moyen) ; format 4 : ni sous q_stop
        if (y <= P.x_fin) break;
        if (v4 && mean < q_stop && m > 0) break;
        M_keep = m + 1;
        double sig = (xm < P.xt[0]) ? 0.0 : interp_at(P.xt, P.st, nt, xm);
        sig *= sfac;
        if (m < 3) sig *= std::sqrt(vfac * P.vtx_fac[m]);
        double b = 0.0;
        if (m < 3) b = bv[m];
        else for (int j = 0; j <= 2 * K; ++j) b += hf[j] * w[m + 2 * K - j];
        double v = mean + sig * b;
        if (v < 0.0) v = 0.0;                       // les profils reconstruits sont >= 0
        out[m] = v;
    }
    out.resize(M_keep);
    // integrale imposee : comme pour un profil reconstruit, l'integrale vaut exactement l'energie d'entree
    // (poids delta/2 au noeud 0, delta ensuite : RecoFile::profile_integral)
    for (int pass = 0; pass < (v4 ? 2 : 1); ++pass) {
        const int Mk = (int)out.size();
        if (Mk > 0) {
            double Ie = 0.5 * delta * out[0];
            for (int m = 1; m < Mk; ++m) Ie += delta * out[m];
            if (Ie > 0.0) {
                const double sc = c * A / Ie;
                for (int m = 0; m < Mk; ++m) out[m] *= sc;
            }
        }
        if (!v4 || pass == 1) break;
        // format 4 : coupe apres le dernier noeud >= kappa q_thr (dernier pad allume), puis motif de fin tire
        const double q_thr = q_threshold(*P.cm, an);
        int il = -1;
        for (int m = 0; m < Mk; ++m) if (out[m] >= kap * q_thr) il = m;
        if (il < 0) break;
        out.resize(il + 1);
        const std::string& mo = draw_motif(*P.cm, an.incl, rng);
        for (size_t k = 0; k < mo.size(); ++k) {
            if (mo[k] == '0') { out.push_back(0.0); continue; }
            const bool after_zero = (k > 0 && mo[k - 1] == '0');
            out.push_back(draw_v(*P.cm, an.incl, after_zero, rng) * q_thr);
        }
    }
    return inside;
}

// mesures de fin et de vertex d'une population (format 4) : fin du profil (fin_lit_prof : dernier noeud >= q_thr
// au-dela de sa position attendue sur le gabarit (xt, qt), decalage et echelle ajustes ; mm, positif = plus loin)
// moins la fonction d'angle fin_f + fin_g : mediane et sigma robuste ; sigma robustes de q_k / moyenne(q3..q7),
// k = 0, 1, 2 (calibration des facteurs du vertex) ; controles : q1/q2 et q0/moyenne(q0..q4)
struct EndVtx {
    double med_mm, s_end_mm, s12, s05;
    double sv[3];                     // sigma robuste de q_k / moyenne(q3 .. q7), k = 0, 1, 2
    double cv[3];                     // correlations 01, 12, 02 deduites de sv et des sigma robustes de q_i / q_j
    long n;
    EndVtx() : med_mm(0), s_end_mm(0), s12(0), s05(0), n(0)
    {
        sv[0] = sv[1] = sv[2] = 0.0;
        cv[0] = cv[1] = cv[2] = 0.0;
    }
};

bool end_vertex_stats(const std::vector<Prof>& pr, const std::vector<Angles>& an, const CommunModel& cm,
                      const std::vector<double>& xt, const std::vector<double>& qt, double delta, EndVtx& E)
{
    std::vector<double> fm, r12, r05, rv[3], rq[3];   // rq : q0/q1, q1/q2, q0/q2
    for (size_t i = 0; i < pr.size(); ++i) {
        double fin;
        if (fin_lit_prof(pr[i], xt, qt, q_threshold(cm, an[i]), delta, fin))
            fm.push_back(fin - eval_fg(cm.incl_c, cm.fin_f, cm.psi_c, cm.fin_g, an[i].incl, an[i].psi));
        double a, b;
        if (vertex_ratios(pr[i], a, b)) { r12.push_back(a); r05.push_back(b); }
        double rk[3];
        if (vertex_node_ratios(pr[i], rk) && rk[1] > 0.0 && rk[2] > 0.0) {
            for (int k = 0; k < 3; ++k) rv[k].push_back(rk[k]);
            rq[0].push_back(rk[0] / rk[1]);
            rq[1].push_back(rk[1] / rk[2]);
            rq[2].push_back(rk[0] / rk[2]);
        }
    }
    if (fm.size() < 20 || r12.size() < 20 || rv[0].size() < 20) return false;
    const Stats sf = compute_stats(fm);
    E.med_mm = sf.median;
    E.s_end_mm = sf.sigma_robust;
    E.s12 = compute_stats(r12).sigma_robust;
    E.s05 = compute_stats(r05).sigma_robust;
    for (int k = 0; k < 3; ++k) E.sv[k] = compute_stats(rv[k]).sigma_robust;
    // correlation de r_i et r_j (r_k = q_k / moyenne(q3..q7)) : var(r_i / r_j) ~ s_i^2 + s_j^2 - 2 c s_i s_j
    const int pi[3] = {0, 1, 0}, pj[3] = {1, 2, 2};
    for (int p = 0; p < 3; ++p) {
        const double si = E.sv[pi[p]], sj = E.sv[pj[p]], sq = compute_stats(rq[p]).sigma_robust;
        E.cv[p] = (si > 0.0 && sj > 0.0) ? (si * si + sj * sj - sq * sq) / (2.0 * si * sj) : 0.0;
    }
    E.n = (long)fm.size();
    return true;
}

// pente de la fin au niveau de coupe typique : kappa x q_thr median / g_moyenne
double end_slope(const std::vector<Angles>& ang, const CommunModel& cm, double ka, double gm,
                 const std::vector<double>& xt, const std::vector<double>& qt, double A_moy)
{
    std::vector<double> qth(ang.size());
    for (size_t r = 0; r < ang.size(); ++r) qth[r] = q_threshold(cm, ang[r]);
    const double qc = ka * compute_stats(qth).median / (gm > 0.0 ? gm : 1.0);
    return tail_slope_mm(xt, qt, qc, A_moy);
}

// valeurs du resume genere au point x (point de grille le plus proche) ; false hors de la grille ou si n < nmin
bool gen_at(const NoiseSummary& Gs, double x, long nmin, double& m, double& sr)
{
    const size_t G = Gs.xg.size();
    if (G == 0 || x < Gs.xg[0] || x > Gs.xg[G - 1]) return false;
    const size_t gi = (size_t)std::floor((x - Gs.xg[0]) / Gs.dx + 0.5);
    if (gi >= G || Gs.n_al[gi] < nmin || Gs.n_res[gi] <= 0) return false;
    m = interp_at(Gs.xg, Gs.m_al, G, x);
    sr = Gs.sres[gi];
    return true;
}

// noeuds de residu du resume genere au point x (point de grille le plus proche) ; 0 hors de la grille
long gen_nres(const NoiseSummary& Gs, double x)
{
    const size_t G = Gs.xg.size();
    if (G == 0 || x < Gs.xg[0] || x > Gs.xg[G - 1]) return 0;
    const size_t gi = (size_t)std::floor((x - Gs.xg[0]) / Gs.dx + 0.5);
    return (gi < G) ? Gs.n_res[gi] : 0;
}

double clamp_ratio(double a, double b)
{
    if (!(a > 0.0) || !(b > 0.0)) return 1.0;
    double r = a / b;
    if (r < 0.5) r = 0.5;
    if (r > 2.0) r = 2.0;
    return r;
}

} // namespace

bool build_local_Z(int Z, std::vector<Prof>& profs, const ZCount& cnt, double delta,
                   const RecoFile& rf, const BuildTableParams& par, const CommunModel* cm)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double Q_ref = par.eps_ref * 1.0e6 / par.W_eV;

    // garde-fou contre les profils aberrants (echecs de la reco), avant tout le reste
    NoiseCheckParams np;
    np.level_frac = par.noise_level_frac;
    np.bulk_frac  = par.noise_bulk_frac;
    np.max_lag    = par.noise_max_lag;
    np.n_levels   = par.noise_n_levels;
    np.pad_mm     = par.noise_pad_mm;
    np.k_aberrant = par.k_aberrant;
    np.n_vertex_res = 0;              // garde-fou : meme analyse qu'en format 3
    AberrantCount AC;
    if ((long)profs.size() >= (long)par.n_min)
        AC = filter_aberrant(Z, profs, delta, np, par.output_dir + "/aberrants", "build_table");

    // plus grand depart recale (avant plafond) : borne de l'extrapolation
    double x_far = -1.0e300;
    for (size_t r = 0; r < profs.size(); ++r)
        if (profs[r].x.back() > x_far) x_far = profs[r].x.back();
    if ((long)profs.size() < (long)par.n_min) {
        std::printf("[build_table] Z = %2d : %ld profil(s) utilisable(s) < n_min = %d, non ecrit\n",
                    Z, (long)profs.size(), par.n_min);
        return false;
    }
    long n_cap = 0;
    if (par.n_max_profils > 0 && (long)profs.size() > (long)par.n_max_profils) {
        std::mt19937 rng((unsigned)(par.seed + 1000 * Z));
        std::shuffle(profs.begin(), profs.end(), rng);
        n_cap = (long)profs.size() - par.n_max_profils;
        profs.resize(par.n_max_profils);
    }
    double keA_min = 1.0e300, keA_max = -1.0e300;
    for (size_t r = 0; r < profs.size(); ++r) {
        if (profs[r].keA < keA_min) keA_min = profs[r].keA;
        if (profs[r].keA > keA_max) keA_max = profs[r].keA;
    }
    // format 4 : angles de chaque profil, mesures de fin et de vertex de la reco (cibles de la calibration)
    std::vector<Angles> ang(profs.size());
    for (size_t r = 0; r < profs.size(); ++r) angles_from_u(profs[r].u, delta, cm ? cm->pitch_cm : 1.0, ang[r]);
    // poids des cases (incl, psi) : nombre de profils (diagnostic du bloc vertex)
    std::vector<double> wcell;
    if (cm) {
        wcell.assign(cm->incl_c.size() * cm->psi_c.size(), 0.0);
        for (size_t r = 0; r < ang.size(); ++r)
            wcell[(size_t)nearest_index(cm->incl_c, ang[r].incl) * cm->psi_c.size() + nearest_index(cm->psi_c, ang[r].psi)] += 1.0;
    }
    EndVtx ER, EG, best_EG;
    bool have_er = false, have_eg = false, best_have_eg = false;
    std::vector<double> xt_ref, qt_ref;
    double vtx_in[3] = {1.0, 1.0, 1.0}, best_vtx[3] = {1.0, 1.0, 1.0};
    double se_in = 0.0, ka_in = 1.0, best_se = 0.0, best_ka = 1.0;
    double vtx_prev[3] = {-1.0, -1.0, -1.0}, T_prev[3] = {0.0, 0.0, 0.0};   // secantes du vertex
    double dv_in[3] = {0.0, 0.0, 0.0}, best_dv[3] = {0.0, 0.0, 0.0};          // ecarts de correlation du vertex
    double dv_prev[3] = {0.0, 0.0, 0.0}, cg_prev[3] = {0.0, 0.0, 0.0};        // secantes des ecarts de correlation
    double gain_v[3] = {1.0, 1.0, 1.0};
    bool have_prev_v = false;

    // ------------------------------------------------------------ analyse (decalage, echelle, bruit local)
    // format 4 : les 3 noeuds du vertex sont exclus du residu par x (sigma_loc), le vertex a son propre facteur
    if (cm) np.n_vertex_res = 3;
    NoiseSummary S;
    if (!analyse_noise_Z(Z, profs, delta, np, false, &S)) {
        std::printf("[build_table] Z = %2d : analyse du bruit impossible, non ecrit\n", Z);
        return false;
    }
    const std::vector<double>& xg = S.xg;
    const size_t G = xg.size();
    const double dx = S.dx;

    // zone mesuree : n_al >= n_min_pt et au moins un noeud de residu
    long j_data = -1;
    for (size_t g = 0; g < G; ++g)
        if (S.n_al[g] >= (long)par.n_min_pt && S.n_res[g] > 0) j_data = (long)g;
    if (j_data < 0) {
        std::printf("[build_table] Z = %2d : aucun point avec n >= n_min_pt = %d, non ecrit\n", Z, par.n_min_pt);
        return false;
    }
    const size_t Gd = (size_t)j_data + 1;
    const double x_data = xg[Gd - 1];
    std::vector<double> q(S.m_al.begin(), S.m_al.begin() + Gd);
    std::vector<double> sl(Gd, 0.0);
    std::vector<long> nn(S.n_al.begin(), S.n_al.begin() + Gd);
    double last = 0.0;
    for (size_t g = 0; g < Gd; ++g) {              // point avec moins de n_min_pt noeuds de residu : valeur du point precedent
        if (S.n_res[g] >= (long)par.n_min_pt) last = S.sres[g];
        sl[g] = last;
    }

    // gabarit des mesures de fin : profil moyen realigne de la reco (zone mesuree)
    if (cm) {
        for (size_t g = 0; g < S.xg.size(); ++g)
            if (S.n_al[g] >= (long)par.n_min_pt) { xt_ref.push_back(S.xg[g]); qt_ref.push_back(S.m_al[g]); }
            else if (!xt_ref.empty()) break;
        have_er = end_vertex_stats(profs, ang, *cm, xt_ref, qt_ref, delta, ER);
        if (!have_er) std::printf("[build_table] Z = %2d : ATTENTION mesures de fin / vertex impossibles, non calibrees\n", Z);
    }
    // ------------------------------------------------------------ extrapolation cote vertex (nombre de points)
    const double x_max_req = par.x_max_fac * x_far;
    size_t ne = 0;
    if (x_max_req > x_data + 0.5 * dx) ne = (size_t)std::ceil((x_max_req - x_data) / dx - 1.0e-9);
    const double x_end = (ne > 0) ? x_data + (double)ne * dx : x_data;

    // ------------------------------------------------------------ calibration par bouclage
    // on genere la meme population (A, integrale), on la mesure avec la meme analyse, et on corrige les parametres
    // d'entree pour que la mesure des profils generes egale celle des profils reconstruits. calib_iter corrections,
    // puis une derniere generation pour le bilan de fermeture.
    const int L = par.noise_max_lag;
    const int K = 2 * L;
    std::vector<double> q_in(q), s_in(sl), rho_in(S.rho), h, rho_h;
    double sd_in = S.sigma_delta_mm, gm_in = S.mean_g, sg_in = S.sigma_g, cdg_in = S.corr_dg;
    // decalage delta et echelle g : calibration lineaire en variance. Modele, pour chaque terme :
    //   variance mesuree = gain x variance d'entree + plancher   (plancher : part produite par le bruit local et l'analyse)
    // iteration 0 : entree nulle -> plancher ; iteration 1 : entree = mesure reco -> gain (secante) ;
    // iterations suivantes : variance d'entree += (variance reco - variance mesuree) / gain, bornee a 0.
    // La covariance delta-g est traitee de meme, avec gain = racine(gain_delta x gain_g).
    const double vd_r = S.sigma_delta_mm * S.sigma_delta_mm;
    const double vg_r = S.sigma_g * S.sigma_g;
    const double cv_r = (S.corr_dg == S.corr_dg) ? S.corr_dg * S.sigma_delta_mm * S.sigma_g : 0.0;
    double vd_in = vd_r, vg_in = vg_r, cv_in = cv_r;
    double vd_m0 = nan, vg_m0 = nan, cv_m0 = nan;           // mesures a entree nulle (planchers)
    double gain_d = nan, gain_g = nan, gain_c = nan;
    if (par.calib_iter >= 1) { vd_in = 0.0; vg_in = 0.0; cv_in = 0.0; }
    std::mt19937 rng((unsigned)(par.seed + 7919 * Z));
    GenParams P;
    NoiseSummary Gs, best_Gs;
    bool have_gen = false;
    long n_over = 0, best_over = 0;
    double rms_q = nan, rms_s = nan, best_rq = nan, best_rs = nan, best_M = 1.0e300;
    int best_it = -1;
    std::vector<double> best_q, best_s, best_rho;
    double best_sd = 0.0, best_gm = 0.0, best_sg = 0.0, best_cdg = 0.0;
    // fin des profils generes : au depart, dernier zero du profil moyen avant son support ; puis corrigee pour que
    // le nombre moyen de noeuds par profil soit celui de la reco (un noeud = delta / A_moy en x)
    double xfin_in = nan, best_xfin = nan;
    for (int it = 0; it <= par.calib_iter; ++it) {
        extend_table(xg, Gd, q_in, s_in, ne, dx, par.n_fit, P.xt, P.qt, P.st);
        const long jz = clean_support(P.qt, P.st);
        if (!(xfin_in == xfin_in)) xfin_in = (jz >= 0) ? P.xt[jz] : P.xt[0] - dx;
        P.x_fin = xfin_in;
        design_filter(rho_in, K, h, rho_h);
        P.h = h;
        if (cm) {
            P.cm = cm;
            for (int k = 0; k < 3; ++k) P.vtx_fac[k] = vtx_in[k];
            P.sig_end_mm = se_in;
            P.kappa = ka_in;
            P.lam_mm = end_slope(ang, *cm, ka_in, gm_in, P.xt, P.qt, S.A_moy);
            cell_filters(rho_in, K, *cm, dv_in, par.vertex_corr_max, P.hcell, P.mcell);
        }
        sd_in = std::sqrt(vd_in);
        sg_in = std::sqrt(vg_in);
        cdg_in = (sd_in > 0.0 && sg_in > 0.0) ? cv_in / (sd_in * sg_in) : 0.0;
        P.sd = sd_in; P.gm = gm_in; P.sg = sg_in; P.cdg = cdg_in;
        std::vector<Prof> gprofs;
        gprofs.reserve(profs.size());
        std::vector<Angles> gang;
        std::vector<double> vals;
        n_over = 0;
        for (size_t r = 0; r < profs.size(); ++r) {
            const double c = profs[r].keA * 1.0e6 / par.W_eV;        // e-/u
            // memes nombres aleatoires pour un profil donne a chaque iteration : l'ecart entre deux iterations
            // ne vient que du changement des parametres (le gain de la calibration est estime sans bruit de tirage)
            rng.seed((unsigned)(par.seed + 7919 * Z + 104729 * (long)r));
            if (!gen_profile(profs[r].A, c, ang[r], P, delta, rng, vals)) ++n_over;
            Prof pr;
            if (vals.size() >= 2 &&
                make_prof(profs[r].A, &vals[0], (int)vals.size(), delta, par.W_eV, Q_ref, par.n_skip, pr) == 0) {
                pr.u[0] = profs[r].u[0]; pr.u[1] = profs[r].u[1]; pr.u[2] = profs[r].u[2];
                gprofs.push_back(pr);
                gang.push_back(ang[r]);
            }
        }
        if (!analyse_noise_Z(Z, gprofs, delta, np, false, &Gs)) {
            std::printf("[build_table] Z = %2d : analyse des profils generes impossible (iteration %d), calibration arretee\n", Z, it);
            break;
        }
        have_gen = true;
        have_eg = (cm && have_er) ? end_vertex_stats(gprofs, gang, *cm, xt_ref, qt_ref, delta, EG) : false;
        // fermeture sur le corps de la trace
        double sq = 0.0, ss = 0.0, nq = 0.0, ns = 0.0;
        for (size_t g = 0; g < Gd; ++g) {
            if (xg[g] < S.x_bulk_lo || xg[g] > S.x_bulk_hi) continue;
            double mg, sg2;
            if (!gen_at(Gs, xg[g], par.n_min_pt, mg, sg2)) continue;
            if (q[g] > 0.0) sq += (mg / q[g] - 1.0) * (mg / q[g] - 1.0);
            // sigma : seulement aux points ou le residu a assez de noeuds des deux cotes (format 4 : les noeuds du
            // vertex sont exclus, les points extremes cote vertex en ont peu)
            if (sl[g] > 0.0 && S.n_res[g] >= (long)par.n_min_pt && gen_nres(Gs, xg[g]) >= (long)par.n_min_pt) {
                ss += (sg2 / sl[g] - 1.0) * (sg2 / sl[g] - 1.0);
                ns += 1.0;
            }
            nq += 1.0;
        }
        rms_q = (nq > 0.0) ? std::sqrt(sq / nq) : nan;
        rms_s = (ns > 0.0) ? std::sqrt(ss / ns) : nan;
        // critere de fermeture : on garde les parametres de la meilleure iteration
        double Mc = 0.0;
        Mc += (S.sigma_delta_mm > 0.0 && Gs.sigma_delta_mm > 0.0) ? std::fabs(std::log(Gs.sigma_delta_mm / S.sigma_delta_mm)) : 1.0e6;
        Mc += (S.sigma_g > 0.0 && Gs.sigma_g > 0.0) ? std::fabs(std::log(Gs.sigma_g / S.sigma_g)) : 1.0e6;
        for (int k = 1; k <= L; ++k)
            Mc += (S.rho[k] == S.rho[k] && Gs.rho[k] == Gs.rho[k]) ? std::fabs(Gs.rho[k] - S.rho[k]) : 1.0e6;
        Mc += (rms_q == rms_q) ? rms_q : 1.0e6;
        Mc += (rms_s == rms_s) ? rms_s : 1.0e6;
        Mc += 0.1 * std::fabs(Gs.nodes_moy - S.nodes_moy);          // longueur : 0.1 par noeud d'ecart moyen
        if (have_eg) {                                                // format 4 : fin et vertex (poids 0.3 : mesures
            double Me = 0.0;                                          // plus bruitees que la fermeture du corps)
            Me += (EG.s_end_mm > 0.0 && ER.s_end_mm > 0.0) ? std::fabs(std::log(EG.s_end_mm / ER.s_end_mm)) : 1.0;
            for (int k = 0; k < 3; ++k) {
                Me += (EG.sv[k] > 0.0 && ER.sv[k] > 0.0) ? std::fabs(std::log(EG.sv[k] / ER.sv[k])) : 1.0;
                Me += std::fabs(EG.cv[k] - ER.cv[k]);
            }
            Me += 0.1 * std::fabs(EG.med_mm - ER.med_mm);                   // 0.1 par mm
            Mc += 0.3 * Me;
        }
        if (par.trace_calib && cm && have_er && have_eg)
            std::printf("[build_table] Z = %2d : trace iteration %d : ecarts %+.3f %+.3f %+.3f ; correlations 01 %.3f / %.3f, "
                        "12 %.3f / %.3f, 02 %.3f / %.3f (reco / generee) ; facteurs vertex %.3g %.3g %.3g ; critere %.4f%s\n",
                        Z, it, dv_in[0], dv_in[1], dv_in[2], ER.cv[0], EG.cv[0], ER.cv[1], EG.cv[1], ER.cv[2], EG.cv[2],
                        vtx_in[0], vtx_in[1], vtx_in[2], Mc, (it >= std::min(3, par.calib_iter)) ? "" : " (non candidate)");
        // format 4 : les premieres iterations (planchers, gains, facteurs de fin et de vertex encore loin) ne sont pas
        // retenues ; candidates a partir de min(3, calib_iter)
        const bool cand = !cm || it >= std::min(3, par.calib_iter);
        if (cand && Mc < best_M) {
            best_M = Mc;
            best_it = it;
            best_Gs = Gs;
            best_rq = rms_q;
            best_rs = rms_s;
            best_over = n_over;
            best_q = q_in;
            best_s = s_in;
            best_rho = rho_in;
            best_sd = sd_in; best_gm = gm_in; best_sg = sg_in; best_cdg = cdg_in;
            best_xfin = xfin_in;
            for (int k = 0; k < 3; ++k) { best_vtx[k] = vtx_in[k]; best_dv[k] = dv_in[k]; }
            best_se = se_in;
            best_ka = ka_in;
            best_EG = EG;
            best_have_eg = have_eg;
        }
        if (it == par.calib_iter) break;
        // corrections
        for (size_t g = 0; g < Gd; ++g) {
            double mg, sg2;
            if (!gen_at(Gs, xg[g], par.n_min_pt, mg, sg2)) continue;
            q_in[g] += q[g] - mg;
            if (q_in[g] < 0.0) q_in[g] = 0.0;
            if (S.n_res[g] >= (long)par.n_min_pt && gen_nres(Gs, xg[g]) >= (long)par.n_min_pt) s_in[g] *= clamp_ratio(sl[g], sg2);
        }
        if (Gs.mean_g > 0.0) gm_in *= S.mean_g / Gs.mean_g;
        if (cm && have_er && have_eg) {
            // format 4 : seuil de coupe kappa sur la mediane de la fin (fin generee trop loin : kappa augmente) ;
            // vertex et dispersion de la fin a partir de l'iteration 1 (a l'iteration 0, decalage et echelle sont nuls
            // en entree) ; x_fin reste le debut du support
            double rk = std::exp(0.4 * (EG.med_mm - ER.med_mm));
            if (rk < 0.5) rk = 0.5;
            if (rk > 2.0) rk = 2.0;
            ka_in *= rk;
            if (ka_in < 0.2) ka_in = 0.2;
            if (ka_in > 20.0) ka_in = 20.0;
            if (it >= 1) {
                // vertex, un facteur par noeud k = 0, 1, 2 : T = variance generee / reco de q_k / moyenne(q3..q7)
                // (cible 1) ; secante sur le facteur (pente estimee entre deux iterations), sinon pas 1 / T
                for (int k = 0; k < 3; ++k) {
                    if (!(EG.sv[k] > 0.0 && ER.sv[k] > 0.0)) continue;
                    const double T = EG.sv[k] * EG.sv[k] / (ER.sv[k] * ER.sv[k]);
                    double vn = vtx_in[k] / T;
                    if (vtx_prev[k] > 0.0 && std::fabs(vtx_in[k] - vtx_prev[k]) > 1.0e-3) {
                        const double slope = (T - T_prev[k]) / (vtx_in[k] - vtx_prev[k]);
                        if (slope > 0.0) vn = vtx_in[k] + (1.0 - T) / slope;
                    }
                    if (!(vn == vn)) vn = vtx_in[k];
                    if (vn > 2.0 * vtx_in[k]) vn = 2.0 * vtx_in[k];
                    if (vn < 0.5 * vtx_in[k]) vn = 0.5 * vtx_in[k];
                    if (vn < 0.05) vn = 0.05;
                    if (vn > 20.0) vn = 20.0;
                    vtx_prev[k] = vtx_in[k];
                    T_prev[k] = T;
                    vtx_in[k] = vn;
                }
                // correlations du vertex : ecart d'entree += (correlation reco - correlation generee) / gain ; gain
                // (secante, par paire) = variation de la correlation generee / variation de l'ecart entre deux
                // iterations, garde s'il est positif, borne a [0.2, 2] (1 au depart) ; pas borne a +- 0.3, ecart a +- 0.9
                for (int k = 0; k < 3; ++k) {
                    if (have_prev_v && std::fabs(dv_in[k] - dv_prev[k]) > 1.0e-3) {
                        const double sl = (EG.cv[k] - cg_prev[k]) / (dv_in[k] - dv_prev[k]);
                        if (sl == sl && sl > 0.0) gain_v[k] = (sl < 0.2) ? 0.2 : ((sl > 5.0) ? 5.0 : sl);
                    }
                    double step = (ER.cv[k] - EG.cv[k]) / gain_v[k];
                    if (step > 0.3) step = 0.3;
                    if (step < -0.3) step = -0.3;
                    dv_prev[k] = dv_in[k];
                    cg_prev[k] = EG.cv[k];
                    dv_in[k] += step;
                    if (dv_in[k] > 0.9) dv_in[k] = 0.9;
                    if (dv_in[k] < -0.9) dv_in[k] = -0.9;
                }
                have_prev_v = true;
                double ve = se_in * se_in + 0.5 * (ER.s_end_mm * ER.s_end_mm - EG.s_end_mm * EG.s_end_mm);
                if (!(ve > 0.0)) ve = 0.0;
                if (ve > 25.0) ve = 25.0;
                se_in = std::sqrt(ve);
            }
        } else {
            xfin_in -= (S.nodes_moy - Gs.nodes_moy) * delta / S.A_moy;
        }
        {
            const double vd_m = Gs.sigma_delta_mm * Gs.sigma_delta_mm;
            const double vg_m = Gs.sigma_g * Gs.sigma_g;
            const double cv_m = (Gs.corr_dg == Gs.corr_dg) ? Gs.corr_dg * Gs.sigma_delta_mm * Gs.sigma_g : 0.0;
            if (it == 0) {
                // planchers mesures ; generation suivante avec la mesure reco en entree
                vd_m0 = vd_m; vg_m0 = vg_m; cv_m0 = cv_m;
                vd_in = vd_r; vg_in = vg_r; cv_in = cv_r;
            } else {
                if (it == 1) {
                    gain_d = (vd_r > 0.0) ? (vd_m - vd_m0) / vd_r : 1.0;
                    gain_g = (vg_r > 0.0) ? (vg_m - vg_m0) / vg_r : 1.0;
                    if (!(gain_d == gain_d)) gain_d = 1.0;
                    if (!(gain_g == gain_g)) gain_g = 1.0;
                    if (gain_d < 0.2) gain_d = 0.2;
                    if (gain_d > 5.0) gain_d = 5.0;
                    if (gain_g < 0.2) gain_g = 0.2;
                    if (gain_g > 5.0) gain_g = 5.0;
                    gain_c = std::sqrt(gain_d * gain_g);
                }
                vd_in += (vd_r - vd_m) / gain_d;
                vg_in += (vg_r - vg_m) / gain_g;
                cv_in += (cv_r - cv_m) / gain_c;
                if (vd_in < 0.0) vd_in = 0.0;
                if (vg_in < 0.0) vg_in = 0.0;
                const double cmax = 0.99 * std::sqrt(vd_in * vg_in);
                if (cv_in > cmax) cv_in = cmax;
                if (cv_in < -cmax) cv_in = -cmax;
            }
        }
        for (int k = 1; k <= L; ++k)
            if (S.rho[k] == S.rho[k] && Gs.rho[k] == Gs.rho[k]) rho_in[k] += S.rho[k] - Gs.rho[k];
    }
    // parametres finaux : ceux de la meilleure iteration (sans generation reussie : parametres mesures, non calibres)
    if (best_it >= 0) {
        q_in = best_q; s_in = best_s; rho_in = best_rho;
        sd_in = best_sd; gm_in = best_gm; sg_in = best_sg; cdg_in = best_cdg;
        xfin_in = best_xfin;
        for (int k = 0; k < 3; ++k) { vtx_in[k] = best_vtx[k]; dv_in[k] = best_dv[k]; }
        se_in = best_se;
        ka_in = best_ka;
        EG = best_EG;
        have_eg = best_have_eg;
        Gs = best_Gs; rms_q = best_rq; rms_s = best_rs; n_over = best_over;
        have_gen = true;
    } else {
        q_in = q; s_in = sl; rho_in = S.rho;
        sd_in = S.sigma_delta_mm; gm_in = S.mean_g; sg_in = S.sigma_g; cdg_in = S.corr_dg;
        have_gen = false;
        std::printf("[build_table] Z = %2d : ATTENTION calibration impossible, parametres mesures non calibres\n", Z);
    }
    extend_table(xg, Gd, q_in, s_in, ne, dx, par.n_fit, P.xt, P.qt, P.st);
    {
        const long jz = clean_support(P.qt, P.st);
        if (!(xfin_in == xfin_in)) xfin_in = (jz >= 0) ? P.xt[jz] : P.xt[0] - dx;
    }
    design_filter(rho_in, K, h, rho_h);
    if (cm) P.lam_mm = end_slope(ang, *cm, ka_in, gm_in, P.xt, P.qt, S.A_moy);
    // diagnostic du bloc vertex avec les parametres retenus
    VtxDiag VD;
    if (cm) {
        std::vector<std::vector<double> > hc, mc;
        cell_filters(rho_in, K, *cm, dv_in, par.vertex_corr_max, hc, mc, &wcell, &VD);
    }

    // ------------------------------------------------------------ ecriture
    char path[2048];
    std::snprintf(path, sizeof(path), "%s/profil_Z%d.dat", par.output_dir.c_str(), Z);
    FILE* f = std::fopen(path, "w");
    if (!f) throw std::runtime_error(std::string("impossible d'ecrire ") + path);
    std::fprintf(f, "# table_profil  format = %d   modele = local\n", cm ? 4 : 3);
    std::fprintf(f, "# source = %s   (reco_profil : %s)\n", par.input_file.c_str(), rf.version().c_str());
    if (cm)
        std::fprintf(f, "# commun = %s   (partie commune du modele : angles, fin de profil ; a donner au generateur)\n",
                     cm->path.c_str());
    std::fprintf(f, "# Z = %d\n", Z);
    std::fprintf(f, "# n_profils = %ld   (profils utilises)\n", S.N);
    std::fprintf(f, "# garde-fou : k_aberrant = %g ; n_aberrants = %ld sur %ld (chi2 %ld (seuil %.3g), delta %ld, g %ld, ajustement %ld)\n",
                 par.k_aberrant, AC.n_out, AC.n_in, AC.n_chi2, AC.s_chi2, AC.n_delta, AC.n_g, AC.n_fit);
    std::fprintf(f, "# n_events = %lld   (evenements traites depuis le debut du fichier, 0 = tous)\n", par.n_events);
    std::fprintf(f, "# one_fragment = %d   (1 : un fragment par evenement, lourd ou leger au hasard ; 0 : les deux)\n",
                 par.one_fragment);
    std::fprintf(f, "# n_ajustes = %ld   (profils avec decalage ajuste ; n_bord = %ld au bord du balayage)\n", S.N_ok, S.n_edge);
    std::fprintf(f, "# n_retenus = %ld   (fragments etiquetes%s de ce Z)\n", cnt.n_sel, par.require_contained ? " et contenus" : "");
    std::fprintf(f, "# n_ecartes = %ld   (integrale totale < Q_ref)\n", cnt.n_ecart);
    std::fprintf(f, "# n_grille = %ld   (trace atteignant la grille ; dkg = %g cm, 0 = controle desactive)\n", cnt.n_grid, par.dkg);
    std::fprintf(f, "# n_courts = %ld   (moins de 2 noeuds apres n_skip)\n", cnt.n_short);
    std::fprintf(f, "# n_plafond = %ld   (retires par n_max_profils = %d, tirage aleatoire)\n", n_cap, par.n_max_profils);
    std::fprintf(f, "# A_moy = %.3f\n", S.A_moy);
    std::fprintf(f, "# KEsurA_min = %.5f   (MeV/u, energie apparente = W x integrale du profil / A, PHD non pris en compte)\n", keA_min);
    std::fprintf(f, "# KEsurA_max = %.5f   (MeV/u)\n", keA_max);
    std::fprintf(f, "# W = %g   (eV)\n", par.W_eV);
    std::fprintf(f, "# eps_ref = %g   (MeV/u, energie apparente residuelle par nucleon au point d'ancrage)\n", par.eps_ref);
    std::fprintf(f, "# Q_ref = %.6g   (e-/u = eps_ref / W : integrale de q dx depuis la fin du profil jusqu'au point d'ancrage)\n", Q_ref);
    std::fprintf(f, "# delta = %.6g   (cm, pas des noeuds de la reco)\n", delta);
    std::fprintf(f, "# dx = %.6g   (cm/u, pas de la table = delta / A_moy)\n", dx);
    std::fprintf(f, "# n_skip = %d   (noeuds retires cote vertex sur chaque profil)\n", par.n_skip);
    std::fprintf(f, "# integration : profil lineaire entre noeuds (noeud m en m delta), demi-chapeau au vertex, dernier chapeau\n");
    std::fprintf(f, "#   entier : le profil s'annule en n_nodes x delta, origine de r (fin du profil)\n");
    std::fprintf(f, "# x : r/A en cm/u, x = 0 au point d'ancrage, x > 0 vers le vertex, x < 0 vers la fin de trace\n");
    std::fprintf(f, "# q_moy : profil moyen (e-/cm) et sigma_loc : ecart-type du bruit local aux noeuds (e-/cm), parametres\n");
    std::fprintf(f, "#   d'ENTREE du generateur, calibres pour que les profils generes, mesures comme les profils reconstruits\n");
    std::fprintf(f, "#   (moyenne realignee sur la chute, residu apres decalage et echelle), reproduisent ces derniers\n");
    std::fprintf(f, "# n_min_pt = %d   (n >= n_min_pt jusqu'a x_max_donnees)\n", par.n_min_pt);
    std::fprintf(f, "# x_max_donnees = %.6g   (au-dela : valeurs extrapolees, colonne n = 0)\n", x_data);
    std::fprintf(f, "# x_max = %.6g   (fin de la table ; x_max_fac = %g x plus grand depart recale observe = %.6g)\n",
                 x_end, par.x_max_fac, x_far);
    std::fprintf(f, "# extrapolation : q_moy lineaire (n_fit = %d derniers points, borne a 0), sigma_loc constant\n", par.n_fit);
    std::fprintf(f, "# calibration : calib_iter = %d   (generation de la meme population, meme analyse, correction des parametres)\n",
                 par.calib_iter);
    if (best_it >= 0)
        std::fprintf(f, "# calibration_iteration_retenue = %d   (meilleure fermeture, critere %.4g)\n", best_it, best_M);
    else
        std::fprintf(f, "# calibration_impossible = 1   (aucune generation analysable : parametres mesures, non calibres)\n");
    std::fprintf(f, "# calibration delta, g : lineaire en variance (variance mesuree = gain x variance d'entree + plancher)\n");
    if (gain_d == gain_d) {
        std::fprintf(f, "# calib_plancher : plancher_delta_mm = %.5g  plancher_g = %.5g  plancher_cov_delta_g = %.5g   (mesure a entree nulle)\n",
                     std::sqrt(vd_m0), std::sqrt(vg_m0), cv_m0);
        std::fprintf(f, "# calib_gain : gain_delta = %.4g  gain_g = %.4g  gain_cov = %.4g   (secante iterations 0 et 1, bornee a [0.2, 5])\n",
                     gain_d, gain_g, gain_c);
    }
    std::fprintf(f, "# integrale imposee : chaque profil genere est remis a l'echelle pour que son integrale vaille KE / W\n");
    std::fprintf(f, "# mesure_reco : delta_sigma_mm = %.5g  g_sigma = %.5g  corr_delta_g = %.4f  rho =", S.sigma_delta_mm,
                 S.sigma_g, S.corr_dg);
    for (int k = 1; k <= L; ++k) std::fprintf(f, " %.4f", S.rho[k]);
    std::fprintf(f, "\n");
    if (have_gen) {
        std::fprintf(f, "# mesure_generee : delta_sigma_mm = %.5g  g_sigma = %.5g  corr_delta_g = %.4f  rho =", Gs.sigma_delta_mm,
                     Gs.sigma_g, Gs.corr_dg);
        for (int k = 1; k <= L; ++k) std::fprintf(f, " %.4f", Gs.rho[k]);
        std::fprintf(f, "\n# fermeture_rms_q_moy = %.4g   fermeture_rms_sigma_loc = %.4g   (ecarts relatifs, corps de la trace)\n",
                     rms_q, rms_s);
        std::fprintf(f, "# longueur : reco_noeuds_par_profil = %.4f  generee_noeuds_par_profil = %.4f  reco_zeros_fin = %.4f  generee_zeros_fin = %.4f\n",
                     S.nodes_moy, Gs.nodes_moy, S.tz_moy, Gs.tz_moy);
        std::fprintf(f, "# n_hors_table = %ld   (fragments dont l'energie depasse l'integrale de la table, derniere generation)\n", n_over);
    }
    std::fprintf(f, "# decalage de la chute (mm, ajuste par moindres carres sur la chute, relatif a la mediane) :\n");
    std::fprintf(f, "# delta_sigma_mm = %.5g   (parametre de generation ; mesure : sigma robuste %.5g, ecart-type %.5g)\n",
                 sd_in, S.sigma_delta_mm, S.std_delta_mm);
    std::fprintf(f, "# delta_frac_demi_pad = %.5f   delta_frac_pad = %.5f   (pad = %g mm)\n", S.frac_half_pad, S.frac_pad,
                 par.noise_pad_mm);
    std::fprintf(f, "# echelle d'amplitude (corps de la trace) :\n");
    std::fprintf(f, "# g_moyenne = %.6g\n", gm_in);
    std::fprintf(f, "# g_sigma = %.5g   (parametre de generation)\n", sg_in);
    std::fprintf(f, "# corr_delta_g = %.4f   (parametre de generation)\n", cdg_in);
    if (cm) {
        std::fprintf(f, "# fin du profil moyen (debut du support de q_moy) :\n");
        std::fprintf(f, "# x_fin = %.7e   (cm/u)\n", xfin_in);
        std::fprintf(f, "# seuil_coupe_facteur = %.5g   (coupe de la fin au seuil kappa q_thr, calibre sur la mediane de la fin)\n", ka_in);
        std::fprintf(f, "# pente_fin_mm = %.5g   (deplacement de la fin, mm, quand ln(seuil) varie de 1 ; pente de q_moy au seuil de coupe)\n", P.lam_mm);
        std::fprintf(f, "# sigma_fin_extra_mm = %.5g   (dispersion ajoutee a la fin, calibree)\n", se_in);
        std::fprintf(f, "# vertex_facteur_variance_0 = %.5g  vertex_facteur_variance_1 = %.5g  vertex_facteur_variance_2 = %.5g   (variance aux noeuds 0, 1, 2 multipliee par ces facteurs, calibres)\n",
                     vtx_in[0], vtx_in[1], vtx_in[2]);
        std::fprintf(f, "# vertex_corr_ecart_01 = %.5g  vertex_corr_ecart_12 = %.5g  vertex_corr_ecart_02 = %.5g   (bloc vertex : correlations du bruit des noeuds 0-1, 1-2, 0-2 = celles du filtre + ces ecarts, calibres)\n",
                     dv_in[0], dv_in[1], dv_in[2]);
        std::fprintf(f, "# vertex_corr_max = %.5g   (correlations visees du bloc vertex bornees a +- cette valeur ; c02 ramenee si besoin dans le domaine defini positif)\n",
                     par.vertex_corr_max);
        std::fprintf(f, "# bloc_vertex_diag : rho_h1_moy = %.4f  rho_h2_moy = %.4f  frac_borne_01 = %.4f  frac_borne_12 = %.4f  frac_borne_02 = %.4f  frac_02_ramenee = %.4f  frac_identite = %.4f   (moyennes sur les profils, filtre de leur case)\n",
                     VD.r1, VD.r2, VD.borne[0], VD.borne[1], VD.borne[2], VD.proj, VD.ident);
        if (have_er)
            std::fprintf(f, "# fin_vertex_reco : mediane_fin_mm = %.4g  sigma_fin_mm = %.4g  sigma_q0_m = %.4g  sigma_q1_m = %.4g  sigma_q2_m = %.4g  corr_01 = %.4g  corr_12 = %.4g  corr_02 = %.4g  sigma_q1_q2 = %.4g  sigma_q0_moy5 = %.4g\n",
                         ER.med_mm, ER.s_end_mm, ER.sv[0], ER.sv[1], ER.sv[2], ER.cv[0], ER.cv[1], ER.cv[2], ER.s12, ER.s05);
        if (have_eg)
            std::fprintf(f, "# fin_vertex_generee : mediane_fin_mm = %.4g  sigma_fin_mm = %.4g  sigma_q0_m = %.4g  sigma_q1_m = %.4g  sigma_q2_m = %.4g  corr_01 = %.4g  corr_12 = %.4g  corr_02 = %.4g  sigma_q1_q2 = %.4g  sigma_q0_moy5 = %.4g\n",
                         EG.med_mm, EG.s_end_mm, EG.sv[0], EG.sv[1], EG.sv[2], EG.cv[0], EG.cv[1], EG.cv[2], EG.s12, EG.s05);
    } else {
        std::fprintf(f, "# fin des profils generes (calibree sur le nombre moyen de noeuds par profil) :\n");
        std::fprintf(f, "# x_fin = %.7e   (cm/u)\n", xfin_in);
    }
    std::fprintf(f, "# bruit local : correlation entre noeuds distants de k = 1 .. %d (corps de la trace, x = %.4g a %.4g)\n",
                 L, S.x_bulk_lo, S.x_bulk_hi);
    std::fprintf(f, "# rho_entree =");
    for (int k = 1; k <= L; ++k) std::fprintf(f, " %.5f", rho_in[k]);
    std::fprintf(f, "\n# rho_filtre =");
    for (int k = 1; k <= L; ++k) std::fprintf(f, " %.5f", rho_h[k]);
    std::fprintf(f, "\n# n_h = %d   (filtre symetrique h_-%d .. h_%d, somme des h^2 = 1)\n", 2 * K + 1, K, K);
    std::fprintf(f, "# h =");
    for (int j = 0; j <= 2 * K; ++j) std::fprintf(f, " %.7e", h[j] + 0.0);
    std::fprintf(f, "\n");
    std::fprintf(f, "# generation, aux noeuds m d'un fragment de masse A (noeud m en x_m, repere de la table) :\n");
    std::fprintf(f, "#   delta_mm, g : un tirage gaussien correle par profil (delta_sigma_mm, g_moyenne, g_sigma, corr_delta_g)\n");
    std::fprintf(f, "#   q_m = g q_moy(x_m - delta_mm / (10 A)) + sigma_loc(x_m) b_m ,  b_m = somme_k h_k w_(m-k) ,\n");
    std::fprintf(f, "#   w : un tirage N(0,1) independant par noeud ; valeurs negatives mises a 0 ; puis profil multiplie par\n");
    std::fprintf(f, "#   (KE / W) / integrale(profil), integrale = delta (q_0 / 2 + somme_(m >= 1) q_m) (e-)\n");
    std::fprintf(f, "#   depart x_d (noeud 0) : point ou l'integrale de g q_moy(x - delta_mm / (10 A)), depuis le debut de la table,\n");
    std::fprintf(f, "#   vaut KE / (A W) (e-/u) ; noeuds x_m = x_d - m delta / A tant que x_m - delta_mm / (10 A) > x_fin\n");
    if (cm) {
        std::fprintf(f, "# format 4 (direction u du fragment, partie commune du fichier commun) : incl, psi, p de u ;\n");
        std::fprintf(f, "#   noeuds generes tant que g q_moy(x_m - delta_mm / (10 A)) >= 0.25 kappa_p q_thr (voir plus bas) ; sigma_loc x\n");
        std::fprintf(f, "#   racine(1 + sigma_f + sigma_g), et aux noeuds 0 a 2 par racine(vertex_facteur_variance_m x (1 + vertex_f + vertex_g)) ;\n");
        std::fprintf(f, "#   filtre : rho_entree + rho_f + rho_g de la case (incl, psi) la plus proche ; bruit filtre des noeuds 0 a 2\n");
        std::fprintf(f, "#   multiplie par Mx = L_t L_g^-1 (Cholesky ; R_g : correlations du filtre, rho_h1 entre voisins, rho_h2 a deux\n");
        std::fprintf(f, "#   noeuds ; R_t = R_g + vertex_corr_ecart_01, _12, _02, bornees a +- 0.95, ecarts divises par 2 tant que R_t\n");
        std::fprintf(f, "#   n'est pas definie positive) ; apres l'integrale imposee, coupe\n");
        std::fprintf(f, "#   apres le dernier noeud >= kappa_p q_thr, kappa_p = seuil_coupe_facteur x exp(-e_mm / pente_fin_mm) (borne : exposant\n");
        std::fprintf(f, "#   dans [-1.5, 1.5]), e_mm = fin_f(incl) + fin_g(psi) + sigma_fin_extra_mm N(0,1) (deplacement de la fin, mm,\n");
        std::fprintf(f, "#   positif = plus loin) ; motif de fin tire (tranche d'inclinaison ; valeurs 'v' en fraction de q_thr), puis\n");
        std::fprintf(f, "#   integrale imposee a nouveau. Tirages par profil, dans l'ordre : z1, z2 (delta, g), z3 (fin), bruit w, motif, 'v'\n");
    }
    std::fprintf(f, "#   implementation de reference : gen_from_table.py (et gen_profile dans table_local.cpp)\n");
    std::fprintf(f, "# KE d'entree de la generation : energie apparente mesuree (PHD et resolution a appliquer avant)\n");
    std::fprintf(f, "# colonnes : x  n  q_moy  sigma_loc\n");
    for (size_t g = 0; g < P.xt.size(); ++g)
        std::fprintf(f, "%.7e %6ld %.7e %.7e\n", P.xt[g], (g < Gd) ? nn[g] : 0L, P.qt[g], P.st[g]);
    std::fclose(f);

    std::printf("[build_table] Z = %2d : %5ld profils (%ld plafond), KE/A app. %.3f-%.3f MeV/u ; mesure reco / generee : "
                "delta %.3g / %.3g mm, g %.3g / %.3g, rho1 %.3f / %.3f, noeuds %.2f / %.2f ; fermeture q %.2g, sigma %.2g (iteration %d) ; %ld points dont %ld extrapoles -> %s\n",
                Z, S.N, n_cap, keA_min, keA_max, S.sigma_delta_mm, have_gen ? Gs.sigma_delta_mm : nan, S.sigma_g,
                have_gen ? Gs.sigma_g : nan, S.rho[1], have_gen ? Gs.rho[1] : nan, S.nodes_moy, have_gen ? Gs.nodes_moy : nan,
                rms_q, rms_s, best_it,
                (long)(Gd + ne), (long)ne, path);
    if (cm && have_er && have_eg)
        std::printf("[build_table] Z = %2d : fin / vertex (reco / generee) : sigma fin %.3g / %.3g mm (ajoutee %.3g mm), "
                    "mediane fin %.3g / %.3g mm (kappa %.3g) ; vertex q0/m %.4g / %.4g, q1/m %.4g / %.4g, q2/m %.4g / %.4g "
                    "(facteurs %.3g %.3g %.3g) ; correlations 01 %.3f / %.3f, 12 %.3f / %.3f, 02 %.3f / %.3f (ecarts %+.3f %+.3f %+.3f) ; "
                    "controles q1/q2 %.4g / %.4g, q0/moy5 %.4g / %.4g\n",
                    Z, ER.s_end_mm, EG.s_end_mm, se_in, ER.med_mm, EG.med_mm, ka_in, ER.sv[0], EG.sv[0], ER.sv[1], EG.sv[1],
                    ER.sv[2], EG.sv[2], vtx_in[0], vtx_in[1], vtx_in[2], ER.cv[0], EG.cv[0], ER.cv[1], EG.cv[1], ER.cv[2],
                    EG.cv[2], dv_in[0], dv_in[1], dv_in[2], ER.s12, EG.s12, ER.s05, EG.s05);
    if (cm)
        std::printf("[build_table] Z = %2d : bloc vertex : filtre rho_h1 %.3f rho_h2 %.3f ; visees 01 %.3f 12 %.3f 02 %.3f ; "
                    "profils dont la case a la correlation bornee (+- %.2f) : 01 %.3f 12 %.3f 02 %.3f ; 02 ramenee %.3f ; identite %.3f ; "
                    "gains %.2f %.2f %.2f\n",
                    Z, VD.r1, VD.r2, VD.r1 + dv_in[0], VD.r1 + dv_in[1], VD.r2 + dv_in[2], par.vertex_corr_max,
                    VD.borne[0], VD.borne[1], VD.borne[2], VD.proj, VD.ident, gain_v[0], gain_v[1], gain_v[2]);
    if (gain_d == gain_d)
        std::printf("[build_table] Z = %2d : calibration delta / g : plancher %.3g mm / %.3g, gain %.3g / %.3g, entree retenue %.3g mm / %.3g%s%s\n",
                    Z, std::sqrt(vd_m0), std::sqrt(vg_m0), gain_d, gain_g, sd_in, sg_in,
                    (sd_in == 0.0) ? " ; ATTENTION delta : plancher >= reco" : "",
                    (sg_in == 0.0) ? " ; ATTENTION g : plancher >= reco" : "");
    return true;
}
