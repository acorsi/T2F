// ---------------------------------------------------------------------------
// etude_recomb.cpp (build_tables) : normalisation du corps, prolongement du profil moyen, Z hors de l'ensemble
// etiquete, ecriture des tables de generation et de la reserve. Fonctions reprises sans changement de
// analysis/table_etude/src/etude_recomb.cpp (la generation de l'etape 5 et les variantes ecartees n'existent pas ici).
// ---------------------------------------------------------------------------
#include "etude_recomb.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

bool fini(double v) { return v == v; }

int tranche(const std::vector<double>& ei, double incl)
{
    const int NI = (int)ei.size() - 1;
    if (NI < 1 || incl < ei[0] || incl > ei[NI]) return -1;
    int ii = 0;
    while (ii < NI - 1 && incl >= ei[ii + 1]) ++ii;
    return ii;
}

// e defini sur tous les noeuds
bool complet(const EtudeFrag& f)
{
    if ((int)f.e.size() != f.n) return false;
    for (int m = 0; m < f.n; ++m)
        if (!fini(f.e[m])) return false;
    return true;
}

// la cible a, sur tous ses noeuds, mu, une case et une moyenne / un sigma de case definis
bool cible_ok(const EtudeFrag& f, const ZMoyenne& Mz)
{
    if ((int)f.b.size() != f.n || (int)f.mun.size() != f.n) return false;
    for (int m = 0; m < f.n; ++m) {
        if (f.b[m] < 0 || !fini(f.mun[m])) return false;
        if (!fini(Mz.mres[f.b[m]]) || !(Mz.sres[f.b[m]] > 0.0)) return false;
    }
    return true;
}

// cle des donneurs : (tranche, n, Z, statut de rallonge de la reco)
// covariance de e (n x n, rangee ligne par ligne) sur les donneurs ids
void covariance(const std::vector<EtudeFrag>& F, const std::vector<size_t>& ids, int n, std::vector<double>& C)
{
    const size_t N = ids.size();
    std::vector<double> mo(n, 0.0);
    for (size_t r = 0; r < N; ++r)
        for (int m = 0; m < n; ++m) mo[m] += F[ids[r]].e[m];
    for (int m = 0; m < n; ++m) mo[m] /= (double)N;
    C.assign(n * n, 0.0);
    for (size_t r = 0; r < N; ++r) {
        const std::vector<double>& e = F[ids[r]].e;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) C[i * n + j] += (e[i] - mo[i]) * (e[j] - mo[j]);
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) { C[i * n + j] /= (double)(N - 1); C[j * n + i] = C[i * n + j]; }
}

// matrice de raccord B = C_SP C_PP^-1 : noeuds S = [s0, s1) predits par les noeuds P = [p0, p1) (|S| lignes, |P|
// colonnes, rangee ligne par ligne) ; C_PP regularisee (+ reg x moyenne de sa diagonale sur la diagonale) ;
// resolution par Cholesky. Retourne false si la matrice n'est pas definie positive.

// ---------------------------------------------------------------------------
struct NormCorps {
    int V;
    std::map<int, std::vector<double> > mb, sb;          // par Z, par case
    std::vector<std::vector<double> > g, hh;             // [tranche][m < V]
    // residu normalise de chaque fragment (vide si non calculable), complet ou non
    std::vector<std::vector<double> > ep;
    std::vector<char> ep_ok;
};

void construit_norm(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, const EtudeParams& par,
                    NormCorps& N)
{
    const std::vector<double>& ei = par.incl_bornes;
    const int NI = (int)ei.size() - 1;
    N.V = par.extrap_m0;
    std::map<int, std::vector<double> > s1, s2;
    std::map<int, std::vector<long> > nn;
    for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it) {
        const size_t G = it->second.xg.size();
        s1[it->first].assign(G, 0.0);
        s2[it->first].assign(G, 0.0);
        nn[it->first].assign(G, 0);
    }
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.r.empty() || (int)f.b.size() != f.n || s1.find(f.Z) == s1.end()) continue;
        if (z_cache(par, f.Z)) continue;    // test B : Z caches hors des statistiques
        std::vector<double>& a1 = s1[f.Z];
        std::vector<double>& a2 = s2[f.Z];
        std::vector<long>& an = nn[f.Z];
        for (int m = N.V; m < f.n; ++m) {
            const int b = f.b[m];
            if (b < 0 || b >= (int)a1.size() || !fini(f.r[m])) continue;
            a1[b] += f.r[m];
            a2[b] += f.r[m] * f.r[m];
            ++an[b];
        }
    }
    for (std::map<int, std::vector<double> >::iterator it = s1.begin(); it != s1.end(); ++it) {
        const int Z = it->first;
        const size_t G = it->second.size();
        N.mb[Z].assign(G, NaN);
        N.sb[Z].assign(G, NaN);
        for (size_t g = 0; g < G; ++g) {
            const long n = nn[Z][g];
            if (n < (long)par.n_min_pt) continue;
            const double m = s1[Z][g] / n;
            const double v = s2[Z][g] / n - m * m;
            if (!(v > 0.0)) continue;
            N.mb[Z][g] = m;
            N.sb[Z][g] = std::sqrt(v);
        }
        // cases sans assez de noeuds du corps (bords : noeuds du vertex seulement cote vertex) : valeurs de la case
        // mesuree la plus proche (le sigma du corps est plat jusqu'au bord, etape 9)
        std::vector<double> m0 = N.mb[Z], s0 = N.sb[Z];
        for (size_t g = 0; g < G; ++g) {
            if (fini(m0[g])) continue;
            for (size_t d = 1; d < G; ++d) {
                if (g >= d && fini(m0[g - d])) { N.mb[Z][g] = m0[g - d]; N.sb[Z][g] = s0[g - d]; break; }
                if (g + d < G && fini(m0[g + d])) { N.mb[Z][g] = m0[g + d]; N.sb[Z][g] = s0[g + d]; break; }
            }
        }
    }
    // test B : Z caches, moyenne et ecart-type du corps extrapoles (ingredients, ranges dans mres et sres)
    for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it)
        if (z_cache(par, it->first)) {
            N.mb[it->first] = it->second.mres;
            N.sb[it->first] = it->second.sres;
        }
    // facteurs du vertex par tranche
    std::vector<std::vector<double> > z1(NI, std::vector<double>(N.V, 0.0)), z2 = z1, zn = z1;
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.r.empty() || (int)f.b.size() != f.n || N.mb.find(f.Z) == N.mb.end()) continue;
        if (z_cache(par, f.Z)) continue;
        const int t = tranche(ei, f.incl);
        if (t < 0) continue;
        const std::vector<double>& mb = N.mb[f.Z];
        const std::vector<double>& sb = N.sb[f.Z];
        for (int m = 0; m < N.V && m < f.n; ++m) {
            const int b = f.b[m];
            if (b < 0 || b >= (int)mb.size() || !fini(mb[b]) || !fini(f.r[m])) continue;
            const double z = (f.r[m] - mb[b]) / sb[b];
            z1[t][m] += z;
            z2[t][m] += z * z;
            zn[t][m] += 1.0;
        }
    }
    N.g.assign(NI, std::vector<double>(N.V, 1.0));
    N.hh.assign(NI, std::vector<double>(N.V, 0.0));
    for (int t = 0; t < NI; ++t)
        for (int m = 0; m < N.V; ++m)
            if (zn[t][m] > 10) {
                const double mo = z1[t][m] / zn[t][m];
                const double v = z2[t][m] / zn[t][m] - mo * mo;
                N.hh[t][m] = mo;
                N.g[t][m] = v > 0.0 ? std::sqrt(v) : 1.0;
            }
    // residus normalises
    N.ep.assign(F.size(), std::vector<double>());
    N.ep_ok.assign(F.size(), 0);
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.r.empty() || (int)f.b.size() != f.n || N.mb.find(f.Z) == N.mb.end()) continue;
        const int t = tranche(ei, f.incl);
        if (t < 0) continue;
        const std::vector<double>& mb = N.mb[f.Z];
        const std::vector<double>& sb = N.sb[f.Z];
        std::vector<double>& e = N.ep[i];
        e.assign(f.n, NaN);
        bool ok = true;
        for (int m = 0; m < f.n; ++m) {
            const int b = f.b[m];
            if (b < 0 || b >= (int)mb.size() || !fini(mb[b]) || !fini(f.r[m])) { ok = false; continue; }
            double z = (f.r[m] - mb[b]) / sb[b];
            if (m < N.V) z = (z - N.hh[t][m]) / N.g[t][m];
            e[m] = z;
        }
        N.ep_ok[i] = ok ? 1 : 0;
    }
}

// covariance du residu normalise pour une cible de n_t = n_d + delta noeuds, construite a partir de celle des
// donneurs de n_d noeuds (Cd, n_d x n_d) : noeuds du vertex (m < V) et noeuds alignes sur la fin (m - delta >= V)
// repris de Cd quand les deux sont dans la meme zone ; sinon (noeuds inseres, ou paire vertex - corps dont l'ecart
// a change) : fonction de covariance du corps c(|i - j|) (moyenne de Cd sur le corps a ecart egal)

} // namespace

// ===========================================================================
// test B : Z caches remplaces par leurs ingredients extrapoles -- voir etude_recomb.hpp
// ===========================================================================

bool z_cache(const EtudeParams& par, int Z)
{
    for (size_t k = 0; k < par.z_caches.size(); ++k)
        if ((int)std::floor(par.z_caches[k] + 0.5) == Z) return true;
    return false;
}

// abscisse ou l'integrale cumulee C du profil moyen atteint T (comme placer_total dans etude_residus) ; au-dela de
// la zone definie : prolongement avec la derniere valeur de mu
static double x_integrale(const std::vector<double>& C, const std::vector<double>& xf, const std::vector<double>& muf,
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

// interpolation lineaire de y(x) (x croissant) ; hors de [x0, xN] : NaN
static double interp_x(const std::vector<double>& xs, const std::vector<double>& ys, double x)
{
    if (xs.size() < 2 || x < xs.front() || x > xs.back()) return NaN;
    const size_t j = (size_t)(std::upper_bound(xs.begin(), xs.end(), x) - xs.begin());
    if (j == 0) return ys.front();
    if (j >= xs.size()) return ys.back();
    const double h = xs[j] - xs[j - 1];
    const double t = (h > 0.0) ? (x - xs[j - 1]) / h : 0.0;
    return ys[j - 1] + t * (ys[j] - ys[j - 1]);
}

// reancrage (ancrage total avec le profil moyen Mh : vertex la ou l'integrale de mu vaut Q / A, origine des x a
// Q_ref) et residus (mun, r, b, e) des fragments idx ; renvoie le nombre de fragments dont Q / A depasse la zone ou mu
// est defini ; x0 = x(Q_ref) (0 attendu), s2 = somme des carres du deplacement du vertex
static long reancrer(std::vector<EtudeFrag>& F, const std::vector<size_t>& idx, const ZMoyenne& Mh, double delta,
                     double Q_ref, double& x0, double& s2, std::vector<char>& est_hors)
{
    const size_t GF = Mh.xf.size(), G = Mh.xg.size();
    std::vector<double> C(GF, 0.0);
    size_t g_last = 0;
    for (size_t g = 1; g < GF; ++g) {
        if (!fini(Mh.muf[g]) || !fini(Mh.muf[g - 1])) break;
        C[g] = C[g - 1] + 0.5 * (Mh.muf[g] + Mh.muf[g - 1]) * Mh.dxf;
        g_last = g;
    }
    x0 = x_integrale(C, Mh.xf, Mh.muf, g_last, Mh.dxf, Q_ref);
    long hors = 0;
    s2 = 0.0;
    est_hors.assign(idx.size(), 0);
    for (size_t r = 0; r < idx.size(); ++r) {
        EtudeFrag& f = F[idx[r]];
        const double xv = x_integrale(C, Mh.xf, Mh.muf, g_last, Mh.dxf, f.Q / f.A) - x0;
        s2 += (xv - f.x[0]) * (xv - f.x[0]);
        for (int m = 0; m < f.n; ++m) f.x[m] = xv - m * delta / f.A;
        if (f.Q / f.A > C[g_last]) { ++hors; est_hors[r] = 1; }
        f.r.assign(f.n, NaN);
        f.mun.assign(f.n, NaN);
        f.e.assign(f.n, NaN);
        f.b.assign(f.n, -1);
        for (int m = 0; m < f.n; ++m) {
            const double tf = (f.x[m] - Mh.xf[0]) / Mh.dxf;
            const long g0 = (long)std::floor(tf);
            if (g0 < 0 || g0 + 1 >= (long)GF) continue;
            const double a = Mh.muf[g0], bb = Mh.muf[g0 + 1];
            if (!fini(a) || !fini(bb)) continue;
            f.mun[m] = f.cnorm * (a + (tf - (double)g0) * (bb - a));
            f.r[m] = f.q[m] - f.mun[m];
            const long gb = (long)std::floor((f.x[m] - Mh.xg[0]) / Mh.dx + 0.5);
            if (gb < 0 || gb >= (long)G) continue;
            f.b[m] = (int)gb;
            if (fini(Mh.mres[gb]) && Mh.sres[gb] > 0.0) f.e[m] = (f.r[m] - Mh.mres[gb]) / Mh.sres[gb];
        }
    }
    return hors;
}

void caches_preparer(std::vector<EtudeFrag>& F, std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par)
{
    // --- lecture : lignes "F Z x_fin" et "P Z eps x mu mb/mu sb/mu" (eps croissant)
    FILE* fi = std::fopen(par.ingredients_caches.c_str(), "r");
    if (!fi) throw std::runtime_error("impossible de lire ingredients_caches = " + par.ingredients_caches);
    std::map<int, double> xfin, emax;
    std::map<int, std::vector<double> > px, pm, pb, ps;
    char ligne[1024];
    while (std::fgets(ligne, sizeof(ligne), fi)) {
        int z = 0;
        if (ligne[0] == 'F') {
            double v = 0.0;
            if (std::sscanf(ligne + 1, "%d %lf", &z, &v) == 2) xfin[z] = v;
        } else if (ligne[0] == 'E') {
            double v = 0.0;
            if (std::sscanf(ligne + 1, "%d %lf", &z, &v) == 2) emax[z] = v;
        } else if (ligne[0] == 'P') {
            double e, x, m, b, s;
            if (std::sscanf(ligne + 1, "%d %lf %lf %lf %lf %lf", &z, &e, &x, &m, &b, &s) == 6) {
                px[z].push_back(x);
                pm[z].push_back(m);
                pb[z].push_back(b);
                ps[z].push_back(s);
            }
        }
    }
    std::fclose(fi);
    const double Q_ref = par.eps_ref * 1.0e6 / par.W_eV;
    std::printf("[caches] test B : %ld Z caches, ingredients %s\n", (long)par.z_caches.size(),
                par.ingredients_caches.c_str());
    for (size_t k = 0; k < par.z_caches.size(); ++k) {
        const int Z = (int)std::floor(par.z_caches[k] + 0.5);
        if (xfin.find(Z) == xfin.end() || px[Z].size() < 2)
            throw std::runtime_error("ingredients_caches : Z caches sans ingredients (Z = " + std::to_string(Z) + ")");
        const std::vector<double>& X = px[Z];
        for (size_t j = 1; j < X.size(); ++j)
            if (!(X[j] > X[j - 1]))
                throw std::runtime_error("ingredients_caches : x non croissant (Z = " + std::to_string(Z) + ")");
        std::vector<size_t> idx;
        double A_sum = 0.0;
        for (size_t i = 0; i < F.size(); ++i)
            if (F[i].Z == Z) { idx.push_back(i); A_sum += F[i].A; }
        if (idx.empty() && par.etape != 11) { std::printf("[caches] Z = %d : aucun fragment, ignore\n", Z); continue; }

        // --- profil moyen extrapole sur les grilles du Z (pas delta / A_moy, sous-pas mu_sous_pas) ;
        //     etape 11 (tables), Z sans fragment : A_moy de la droite A_moy(Z) ajustee sur les Z etiquetes
        ZMoyenne Mh;
        Mh.Z = Z;
        Mh.N = (long)idx.size();
        if (!idx.empty()) Mh.A_moy = A_sum / (double)idx.size();
        else {
            double s0 = 0, s1 = 0, s2 = 0, t0 = 0, t1 = 0;
            for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it) {
                if (z_cache(par, it->first) || !(it->second.A_moy > 0.0)) continue;
                const double z = it->first, a = it->second.A_moy;
                s0 += 1; s1 += z; s2 += z * z; t0 += a; t1 += z * a;
            }
            const double den = s0 * s2 - s1 * s1;
            if (s0 < 2 || den == 0.0) throw std::runtime_error("caches_preparer : A_moy(Z) non ajustable");
            const double pente = (s0 * t1 - s1 * t0) / den;
            Mh.A_moy = (t0 - pente * s1) / s0 + pente * Z;
        }
        Mh.dx = delta / Mh.A_moy;
        Mh.xfin_ext = xfin[Z];
        const double dx = Mh.dx;
        const long j_lo = (long)std::floor((X.front() - 3.0 * dx) / dx) - 1;
        const long j_hi = (long)std::floor(X.back() / dx);
        const size_t G = (size_t)(j_hi - j_lo + 1);
        const int sp = (par.mu_sous_pas > 0) ? par.mu_sous_pas : 1;
        const size_t GF = (G - 1) * (size_t)sp + 1;
        Mh.dxf = dx / sp;
        Mh.xg.resize(G);
        for (size_t g = 0; g < G; ++g) Mh.xg[g] = (double)(j_lo + (long)g) * dx;
        Mh.xf.resize(GF);
        Mh.muf.assign(GF, NaN);
        for (size_t g = 0; g < GF; ++g) {
            Mh.xf[g] = Mh.xg[0] + (double)g * Mh.dxf;
            Mh.muf[g] = (Mh.xf[g] < X.front()) ? 0.0 : interp_x(X, pm[Z], Mh.xf[g]);
        }
        Mh.mu.assign(G, NaN);
        Mh.nmu.assign(G, (long)idx.size());
        Mh.rn.assign(G, (long)idx.size());
        Mh.mres.assign(G, NaN);
        Mh.sres.assign(G, NaN);
        Mh.mu_max = 0.0;
        for (size_t g = 0; g < G; ++g) {
            const double xg = Mh.xg[g];
            Mh.mu[g] = Mh.muf[g * sp];
            if (fini(Mh.mu[g]) && Mh.mu[g] > Mh.mu_max) Mh.mu_max = Mh.mu[g];
            if (xg < X.front()) {               // sous la zone extrapolee : valeurs du premier point (comme les
                Mh.mres[g] = pb[Z].front() * pm[Z].front();   //   cases du corps sans statistique)
                Mh.sres[g] = ps[Z].front() * pm[Z].front();
            } else {
                const double m = interp_x(X, pm[Z], xg);
                Mh.mres[g] = interp_x(X, pb[Z], xg) * m;
                Mh.sres[g] = interp_x(X, ps[Z], xg) * m;
            }
        }

        if (idx.empty()) {                       // etape 11 : Z sans fragment, profil moyen seulement
            std::printf("[caches] Z = %d : aucun fragment (tables) ; A_moy %.2f (droite A_moy(Z)) ; x_fin mediane "
                        "extrapolee %.6f cm/u\n", Z, Mh.A_moy, Mh.xfin_ext);
            M[Z] = Mh;
            continue;
        }
        // --- reancrage (ancrage total avec le mu extrapole) et residus des fragments du Z
        double x0 = 0.0, s2 = 0.0;
        std::vector<char> est_hors;
        const long hors = reancrer(F, idx, Mh, delta, Q_ref, x0, s2, est_hors);
        long prol = 0;
        for (size_t r = 0; r < idx.size(); ++r)
            if (!est_hors[r] && emax.find(Z) != emax.end() && F[idx[r]].keA > emax[Z]) ++prol;
        std::printf("[caches] Z = %d : %ld fragments, A_moy %.2f ; x(eps_ref) extrapole %.3g mm (0 attendu) ; "
                    "x_fin mediane extrapolee %.6f cm/u ; vertex deplace de %.3f mm rms par rapport a l'ancrage "
                    "mesure ; vertex dans le prolongement en loi de puissance (KE/A > %.3f) : %ld ; au-dela de la zone "
                    "definie (cibles perdues) : %ld\n", Z, (long)idx.size(), Mh.A_moy, 10.0 * Mh.A_moy * x0,
                    Mh.xfin_ext, 10.0 * Mh.A_moy * std::sqrt(s2 / (double)idx.size()),
                    emax.find(Z) != emax.end() ? emax[Z] : NaN, prol, hors);
        M[Z] = Mh;
    }
}

// profil moyen des Z etiquetes prolonge cote vertex (cle prolongement_mu) -- voir etude_recomb.hpp
void prolonger_mu(std::vector<EtudeFrag>& F, std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par)
{
    FILE* fi = std::fopen(par.prolongement_mu.c_str(), "r");
    if (!fi) throw std::runtime_error("impossible de lire prolongement_mu = " + par.prolongement_mu);
    std::map<int, std::vector<double> > px, pm;
    char ligne[1024];
    while (std::fgets(ligne, sizeof(ligne), fi)) {
        int z = 0;
        double e, x, m, b, s;
        if (ligne[0] == 'P' && std::sscanf(ligne + 1, "%d %lf %lf %lf %lf %lf", &z, &e, &x, &m, &b, &s) == 6) {
            px[z].push_back(x);
            pm[z].push_back(m);
        }
    }
    std::fclose(fi);
    const double Q_ref = par.eps_ref * 1.0e6 / par.W_eV;
    long n_tot = 0, n_rec = 0, n_av = 0, n_ap = 0, n_cases = 0;
    int n_z = 0;
    for (std::map<int, ZMoyenne>::iterator it = M.begin(); it != M.end(); ++it) {
        const int Z = it->first;
        if (z_cache(par, Z) || px.find(Z) == px.end() || px[Z].size() < 2) continue;
        ZMoyenne& Mz = it->second;
        const size_t GF = Mz.xf.size(), G = Mz.xg.size();
        if (G < 2) continue;
        const size_t sp = (GF - 1) / (G - 1);
        // dernier point defini (zone mesuree et son prolongement lineaire de 3 noeuds) ; integrale avant prolongement
        long gl = -1;
        for (size_t g = 0; g < GF; ++g) if (fini(Mz.muf[g])) gl = (long)g;
        if (gl < 1) continue;
        double C_av = 0.0;
        for (long g = 1; g <= gl; ++g)
            if (fini(Mz.muf[g]) && fini(Mz.muf[g - 1])) C_av += 0.5 * (Mz.muf[g] + Mz.muf[g - 1]) * Mz.dxf;
        // raccord continu : facteur k = mu mesure / mu du fichier au dernier point defini
        // fragments du Z dont le profil moyen n'est pas defini sur tous les noeuds (avant toute modification)
        std::vector<char> incomplet(F.size(), 0);
        for (size_t i = 0; i < F.size(); ++i) {
            if (F[i].Z != Z || F[i].e.empty()) continue;
            ++n_tot;
            if (!cible_ok(F[i], Mz)) { incomplet[i] = 1; ++n_av; }
        }
        const double v0 = interp_x(px[Z], pm[Z], Mz.xf[gl]);
        long ajoutes = 0;
        if (v0 > 0.0) {
            const double k = Mz.muf[gl] / v0;
            for (size_t g = (size_t)gl + 1; g < GF; ++g) {
                const double v = interp_x(px[Z], pm[Z], Mz.xf[g]);
                if (!fini(v)) break;
                Mz.muf[g] = k * v;
                ++ajoutes;
            }
        }
        if (ajoutes > 0) ++n_z;
        // grille grossiere : mu ; moyenne et ecart-type du residu (tous noeuds) des cases ou mu est defini mais pas
        // eux (trop peu de noeuds : cases nouvelles cote vertex, et cases extremes cote fin) : valeur definie la plus
        // proche (vers la fin d'abord, puis vers le vertex pour les premieres cases)
        double mr = NaN, sr = NaN;
        for (size_t g = 0; g < G; ++g) {
            if (!fini(Mz.mu[g]) && g * sp < GF) Mz.mu[g] = Mz.muf[g * sp];
            if (fini(Mz.mres[g]) && Mz.sres[g] > 0.0) { mr = Mz.mres[g]; sr = Mz.sres[g]; }
            else if (fini(Mz.mu[g]) && fini(mr)) { Mz.mres[g] = mr; Mz.sres[g] = sr; ++n_cases; }
        }
        mr = NaN;
        for (long g = (long)G - 1; g >= 0; --g) {
            if (fini(Mz.mres[g]) && Mz.sres[g] > 0.0) { mr = Mz.mres[g]; sr = Mz.sres[g]; }
            else if (fini(Mz.mu[g]) && fini(mr)) { Mz.mres[g] = mr; Mz.sres[g] = sr; ++n_cases; }
        }
        // fragments a reancrer : vertex au-dela de la zone definie avant prolongement, ou residu incomplet
        std::vector<size_t> idx;
        for (size_t i = 0; i < F.size(); ++i) {
            const EtudeFrag& f = F[i];
            if (f.Z != Z || f.e.empty()) continue;
            if (incomplet[i] || f.Q / f.A > C_av) idx.push_back(i);
        }
        double x0 = 0.0, s2 = 0.0;
        std::vector<char> est_hors;
        reancrer(F, idx, Mz, delta, Q_ref, x0, s2, est_hors);
        n_rec += (long)idx.size();
        for (size_t r = 0; r < idx.size(); ++r) if (!cible_ok(F[idx[r]], Mz)) ++n_ap;
    }
    std::printf("[prolongement_mu] %s : %d Z prolonges cote vertex ; %ld cases completees (moyenne et ecart-type du "
                "residu) ; %ld fragments, %ld reancres ou recalcules ; profil moyen non defini sur le fragment : %ld "
                "avant, %ld apres\n", par.prolongement_mu.c_str(), n_z, n_cases, n_tot, n_rec, n_av, n_ap);
}

// ===========================================================================
// etape 11 : ecriture des tables de generation -- voir etude_recomb.hpp
// ===========================================================================

// limites en eps lues dans un fichier d'ingredients (etude_trace11.py) : ligne "E Z eps" (fin de la zone mesuree)
// et plus grand eps des lignes "P" (fin de la zone prolongee)
static void lire_limites_eps(const std::string& path, std::map<int, double>& e_def, std::map<int, double>& e_max)
{
    FILE* fi = std::fopen(path.c_str(), "r");
    if (!fi) throw std::runtime_error("impossible de lire " + path);
    char ligne[1024];
    while (std::fgets(ligne, sizeof(ligne), fi)) {
        int z = 0;
        double e = 0.0;
        if (ligne[0] == 'E' && std::sscanf(ligne + 1, "%d %lf", &z, &e) == 2) e_def[z] = e;
        else if (ligne[0] == 'P' && std::sscanf(ligne + 1, "%d %lf", &z, &e) == 2) {
            if (e_max.find(z) == e_max.end() || e > e_max[z]) e_max[z] = e;
        }
    }
    std::fclose(fi);
}

static FILE* ouvrir_table(const std::string& dir, const char* nom)
{
    const std::string p = dir + "/" + nom;
    FILE* f = std::fopen(p.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + p);
    return f;
}

static void ecrire_liste(FILE* f, const char* cle, const std::vector<double>& v)
{
    std::fprintf(f, "%s =", cle);
    for (size_t i = 0; i < v.size(); ++i) std::fprintf(f, "%s %g", i ? "," : "", v[i]);
    std::fprintf(f, "\n");
}

void etude_tables(std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                  const std::string& dir)
{
    const std::vector<double>& ei = par.incl_bornes;
    const int NI = (int)ei.size() - 1;
    const double Q_ref = par.eps_ref * 1.0e6 / par.W_eV;

    // --- mediane de x_fin par Z (tous les profils retenus, reserve exclue) ; Z hors : extrapolee ; dend des profils
    std::map<int, double> med;
    {
        std::map<int, std::vector<double> > xz;
        for (size_t i = 0; i < F.size(); ++i)
            if (!F[i].e.empty() && !z_cache(par, F[i].Z)) xz[F[i].Z].push_back(F[i].x[F[i].n - 1] - delta / F[i].A);
        for (std::map<int, std::vector<double> >::iterator it = xz.begin(); it != xz.end(); ++it) {
            std::vector<double>& v = it->second;
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            med[it->first] = v[v.size() / 2];
        }
        for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it)
            if (z_cache(par, it->first) && fini(it->second.xfin_ext)) med[it->first] = it->second.xfin_ext;
    }
    std::vector<double> dend(F.size(), NaN);
    for (size_t i = 0; i < F.size(); ++i)
        if (!F[i].e.empty() && med.find(F[i].Z) != med.end())
            dend[i] = 10.0 * F[i].A * (F[i].x[F[i].n - 1] - delta / F[i].A - med[F[i].Z]);

    // --- normalisation corps (memes donnees que l'etape 5 : tous les profils retenus, Z hors exclus)
    NormCorps NC;
    construit_norm(F, M, par, NC);

    // --- donneurs : profils retenus d'un Z etiquete (pas Z hors), residu calcule, inclinaison dans les tranches
    std::vector<size_t> dons;
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.e.empty() || z_cache(par, f.Z) || tranche(ei, f.incl) < 0) continue;
        dons.push_back(i);
    }

    // --- cellules (tranche, n) : donneurs complets dont le residu normalise est complet (comme celN, etape 5)
    std::map<long, std::vector<size_t> > celN;
    for (size_t r = 0; r < dons.size(); ++r) {
        const size_t i = dons[r];
        if (complet(F[i]) && NC.ep_ok[i]) celN[(long)tranche(ei, F[i].incl) * 1000 + F[i].n].push_back(i);
    }

    // --- tirage de fin : groupes par Z (comme TirageFin::construit, tous les profils retenus comme donneurs de fin) ;
    //     Z hors : groupe forme des Z etiquetes voisins (fenetre elargie dans fin_dz_liste)
    const int NR = 3;
    std::map<int, std::vector<size_t> > donZ;
    for (size_t r = 0; r < dons.size(); ++r) donZ[F[dons[r]].Z].push_back(dons[r]);
    std::vector<int> zfin;
    for (std::map<int, std::vector<size_t> >::const_iterator it = donZ.begin(); it != donZ.end(); ++it)
        zfin.push_back(it->first);
    for (size_t k = 0; k < par.z_hors.size(); ++k) zfin.push_back((int)std::floor(par.z_hors[k] + 0.5));
    std::sort(zfin.begin(), zfin.end());

    std::map<int, double> e_def, e_max;
    lire_limites_eps(par.prolongement_mu, e_def, e_max);
    lire_limites_eps(par.ingredients_hors, e_def, e_max);

    char fmt[64];
    // ------------------------------------------------------------------ parametres.txt
    {
        FILE* f = ouvrir_table(dir, "parametres.txt");
        std::fprintf(f, "# tables de generation de profils (etude_residu, etape 11) : parametres de construction et de la "
                        "methode\n");
        std::fprintf(f, "input_file = %s\nn_profils_retenus = %ld\n", par.input_file.c_str(), (long)F.size());
        std::fprintf(f, "reserve_modulo = %d\nreserve_reste = %d\n", par.reserve_modulo, par.reserve_reste);
        std::fprintf(f, "one_fragment = %d\nseed = %d\n", par.one_fragment, par.seed);
        std::fprintf(f, "W_eV = %.10g\neps_ref = %.10g\nQ_ref = %.10g\ndelta_cm = %.10g\npad_pitch_cm = %.10g\n",
                     par.W_eV, par.eps_ref, Q_ref, delta, par.pad_pitch_cm);
        std::fprintf(f, "incl_max = %g\ntheta_cible_max = %g\n", par.incl_max, par.theta_cible_max);
        ecrire_liste(f, "incl_bornes", ei);
        ecrire_liste(f, "z_hors", par.z_hors);
        std::fprintf(f, "extrap_m0 = %d\nseg_min = %d\nseg_max = %d\nraccord_fen = %d\nraccord_reg = %.10g\n"
                        "raccord_min = %d\ndon_voisins = %d\nmoy_voisins = %d\ndon_n_ecart = %d\ndon_n_sens = %d\n"
                        "don_min = %d\ndon_k_max = %d\nfin_rapport = %d\nfin_phase = %.10g\nfin_k_min = %d\nfin_n_min = %d\n",
                     par.extrap_m0, par.seg_min, par.seg_max, par.raccord_fen, par.raccord_reg, par.raccord_min,
                     par.don_voisins, par.moy_voisins, par.don_n_ecart, par.don_n_sens, par.don_min, par.don_k_max, par.fin_rapport,
                     par.fin_phase, par.fin_k_min, par.fin_n_min);
        ecrire_liste(f, "don_dz_liste", par.don_dz_liste);
        ecrire_liste(f, "fin_dz_liste", par.fin_dz_liste);
        std::fprintf(f, "n_cellule_moyenne_min = 30\n");
        std::fclose(f);
    }
    // ------------------------------------------------------------------ profils_moyens.txt
    {
        FILE* f = ouvrir_table(dir, "profils_moyens.txt");
        std::fprintf(f, "# profil moyen par Z (repere de l'ancrage total : x en cm/u, x = 0 la ou l'integrale du profil "
                        "moyen depuis la fin vaut Q_ref)\n"
                        "# Z  Z statut(0 mesure, 1 extrapole) A_moy x_fin_mediane(cm/u) eps_defini eps_max_prolonge "
                        "xf0 dxf GF xg0 dx G\n"
                        "# F  Z g xf(cm/u) mu(e-/cm)            grille fine (mu = 0 avant le debut ; nan : non defini)\n"
                        "# C  Z g xg(cm/u) mres sres mb sb       cases (pas dx) : moyenne et ecart-type du residu (mres, "
                        "sres) et du corps (mb, sb, normalisation)\n");
        for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it) {
            const int Z = it->first;
            const ZMoyenne& Mz = it->second;
            if (med.find(Z) == med.end() || NC.mb.find(Z) == NC.mb.end()) continue;
            const std::vector<double>& mb = NC.mb.find(Z)->second;
            const std::vector<double>& sb = NC.sb.find(Z)->second;
            std::fprintf(f, "Z %d %d %.6f %.10e %.6e %.6e %.10e %.10e %ld %.10e %.10e %ld\n", Z, z_cache(par, Z) ? 1 : 0,
                         Mz.A_moy, med[Z], e_def.count(Z) ? e_def[Z] : NaN, e_max.count(Z) ? e_max[Z] : NaN, Mz.xf[0],
                         Mz.dxf, (long)Mz.xf.size(), Mz.xg[0], Mz.dx, (long)Mz.xg.size());
            for (size_t g = 0; g < Mz.xf.size(); ++g)
                std::fprintf(f, "F %d %ld %.10e %.8e\n", Z, (long)g, Mz.xf[g], Mz.muf[g]);
            for (size_t g = 0; g < Mz.xg.size(); ++g)
                std::fprintf(f, "C %d %ld %.10e %.8e %.8e %.8e %.8e\n", Z, (long)g, Mz.xg[g], Mz.mres[g], Mz.sres[g],
                             g < mb.size() ? mb[g] : NaN, g < sb.size() ? sb[g] : NaN);
        }
        std::fclose(f);
    }
    // ------------------------------------------------------------------ norm_vertex.txt
    {
        FILE* f = ouvrir_table(dir, "norm_vertex.txt");
        std::fprintf(f, "# normalisation des noeuds du vertex (m < V = %d) par tranche d'inclinaison : z' = (z - h) / g\n"
                        "# tranche m g h\n", NC.V);
        for (int t = 0; t < NI; ++t)
            for (int m = 0; m < NC.V; ++m) std::fprintf(f, "%d %d %.8e %.8e\n", t, m, NC.g[t][m], NC.hh[t][m]);
        std::fclose(f);
    }
    // ------------------------------------------------------------------ cellules.txt
    long n_cel = 0, n_cov = 0, n_moy = 0;
    {
        FILE* f = ouvrir_table(dir, "cellules.txt");
        std::fprintf(f, "# cellules (tranche, n) des residus normalises des donneurs complets\n"
                        "# N  tranche n effectif\n"
                        "# M  tranche n moyenne_0 .. moyenne_{n-1}        (effectif >= 30)\n"
                        "# C  tranche n i C_i0 .. C_i{n-1}                 covariance, une ligne par i (effectif >= "
                        "raccord_min)\n");
        for (std::map<long, std::vector<size_t> >::const_iterator it = celN.begin(); it != celN.end(); ++it) {
            const int t = (int)(it->first / 1000), n = (int)(it->first % 1000);
            const std::vector<size_t>& ids = it->second;
            ++n_cel;
            std::fprintf(f, "N %d %d %ld\n", t, n, (long)ids.size());
            if (ids.size() >= 30) {
                std::vector<double> mo(n, 0.0);
                for (size_t r = 0; r < ids.size(); ++r)
                    for (int m = 0; m < n; ++m) mo[m] += NC.ep[ids[r]][m];
                std::fprintf(f, "M %d %d", t, n);
                for (int m = 0; m < n; ++m) std::fprintf(f, " %.8e", mo[m] / (double)ids.size());
                std::fprintf(f, "\n");
                ++n_moy;
            }
            if ((int)ids.size() >= par.raccord_min) {
                std::vector<EtudeFrag> tmp(ids.size());
                std::vector<size_t> id2(ids.size());
                for (size_t r = 0; r < ids.size(); ++r) { tmp[r].e = NC.ep[ids[r]]; id2[r] = r; }
                std::vector<double> C;
                covariance(tmp, id2, n, C);
                for (int i = 0; i < n; ++i) {
                    std::fprintf(f, "C %d %d %d", t, n, i);
                    for (int j = 0; j < n; ++j) std::fprintf(f, " %.8e", C[i * n + j]);
                    std::fprintf(f, "\n");
                }
                ++n_cov;
            }
        }
        std::fclose(f);
    }
    // ------------------------------------------------------------------ fin_groupes.txt
    long n_grp = 0;
    std::vector<int> z_sans_fin;
    {
        FILE* f = ouvrir_table(dir, "fin_groupes.txt");
        std::fprintf(f, "# tirage de la fin : pour chaque Z, groupe des donneurs de Z dans [Z - dz, Z + dz] (toutes "
                        "tranches) ; regions en KE/A (bornes b0 < b1 < b2 < b3, quantiles 0, 1/3, 2/3, 1) ;\n"
                        "# dz : premier de fin_dz_liste ou chaque (region, tranche) a au moins fin_n_min donneurs non "
                        "rallonges (sinon le dernier)\n"
                        "# Z dz x_fin_mediane(cm/u) b0 b1 b2 b3 N_groupe\n");
        for (size_t kz = 0; kz < zfin.size(); ++kz) {
            const int Z = zfin[kz];
            if (med.find(Z) == med.end()) { z_sans_fin.push_back(Z); continue; }
            std::vector<size_t> g;
            std::vector<double> bornes(NR + 1, 0.0);
            int dz = 0;
            for (size_t l = 0; l < par.fin_dz_liste.size(); ++l) {
                dz = (int)par.fin_dz_liste[l];
                g.clear();
                for (int z = Z - dz; z <= Z + dz; ++z) {
                    std::map<int, std::vector<size_t> >::const_iterator it = donZ.find(z);
                    if (it != donZ.end()) g.insert(g.end(), it->second.begin(), it->second.end());
                }
                if (g.empty()) continue;
                std::vector<double> k(g.size());
                for (size_t r = 0; r < g.size(); ++r) k[r] = F[g[r]].keA;
                std::sort(k.begin(), k.end());
                bornes[0] = k.front();
                bornes[NR] = k.back();
                for (int r = 1; r < NR; ++r) {
                    const double rr = (double)r / NR * (k.size() - 1);
                    const size_t i0 = (size_t)rr;
                    bornes[r] = (i0 + 1 >= k.size()) ? k.back() : k[i0] + (rr - i0) * (k[i0 + 1] - k[i0]);
                }
                std::vector<long> cnt(NR * NI, 0);
                for (size_t r = 0; r < g.size(); ++r) {
                    if (F[g[r]].dL > 0.0) continue;
                    int ir = 0;
                    while (ir < NR - 1 && F[g[r]].keA >= bornes[ir + 1]) ++ir;
                    ++cnt[ir * NI + tranche(ei, F[g[r]].incl)];
                }
                long cmin = cnt[0];
                for (size_t c = 1; c < cnt.size(); ++c) if (cnt[c] < cmin) cmin = cnt[c];
                if (cmin >= par.fin_n_min) break;
            }
            if (g.empty()) { z_sans_fin.push_back(Z); continue; }
            std::fprintf(f, "%d %d %.10e %.8e %.8e %.8e %.8e %ld\n", Z, dz, med[Z], bornes[0], bornes[1], bornes[2],
                         bornes[3], (long)g.size());
            ++n_grp;
        }
        std::fclose(f);
    }
    // ------------------------------------------------------------------ donneurs.txt
    long n_comp = 0, n_epok = 0;
    {
        FILE* f = ouvrir_table(dir, "donneurs.txt");
        std::fprintf(f, "# donneurs : profils retenus des Z etiquetes (reserve exclue), residu calcule, inclinaison dans "
                        "les tranches\n"
                        "# id ev Z A incl(deg) keA(MeV/u) n rallonge(0/1) tranche dend(mm) complet ep_ok "
                        "lr_1 lr_2 lr_3 ep_0 .. ep_{n-1}\n"
                        "#   lr_k = ln(q[n-k] / q[n-k-1]) (noeuds de fin, nan si non positif) ; ep : residu normalise "
                        "(noeud 0 au vertex)\n");
        for (size_t r = 0; r < dons.size(); ++r) {
            const size_t i = dons[r];
            const EtudeFrag& d = F[i];
            const bool cp = complet(d);
            if (cp) ++n_comp;
            if (NC.ep_ok[i]) ++n_epok;
            std::fprintf(f, "%ld %ld %d %d %.5f %.6e %d %d %d %.6e %d %d", (long)r, d.ev, d.Z, d.A, d.incl, d.keA, d.n,
                         d.dL > 0.0 ? 1 : 0, tranche(ei, d.incl), dend[i], cp ? 1 : 0, NC.ep_ok[i] ? 1 : 0);
            for (int k = 1; k <= 3; ++k) {
                const int m = d.n - k;
                double lr = NaN;
                if (m >= 1 && d.q[m] > 0.0 && d.q[m - 1] > 0.0) lr = std::log(d.q[m] / d.q[m - 1]);
                std::fprintf(f, " %.6e", lr);
            }
            const std::vector<double>& ep = NC.ep[i];
            for (int m = 0; m < d.n; ++m) std::fprintf(f, " %.6e", m < (int)ep.size() ? ep[m] : NaN);
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }
    std::snprintf(fmt, sizeof(fmt), "%s", dir.c_str());
    std::printf("[tables] %s : %ld Z (profils moyens), %ld donneurs (%ld complets, %ld residu normalise complet), "
                "%ld cellules (%ld moyennes, %ld covariances), %ld groupes de fin\n", fmt, (long)M.size(),
                (long)dons.size(), n_comp, n_epok, n_cel, n_moy, n_cov, n_grp);
    if (!z_sans_fin.empty()) {
        std::printf("[tables] ATTENTION : Z sans groupe de fin (pas de donneur dans la fenetre fin_dz_liste) :");
        for (size_t k = 0; k < z_sans_fin.size(); ++k) std::printf(" %d", z_sans_fin[k]);
        std::printf("\n");
    }
    for (size_t k = 0; k < par.z_hors.size(); ++k) {
        const int Z = (int)std::floor(par.z_hors[k] + 0.5);
        if (M.find(Z) == M.end()) std::printf("[tables] ATTENTION : Z hors %d sans profil moyen\n", Z);
    }
}

// etape 11 avec reserve = 2 : fragments de la reserve (entrees du generateur et profil reel), pour la validation
void etude_reserve(const std::vector<EtudeFrag>& F, const EtudeParams& par, const std::string& dir)
{
    FILE* f = ouvrir_table(dir, "reserve.txt");
    std::fprintf(f, "# reserve de validation (evenements d'indice %% %d == %d) : fragments retenus par la selection\n"
                    "# ev Z A incl(deg) psi(deg) keA(MeV/u) Q(e-) n rallonge(0/1) q_0 .. q_{n-1} (e-/cm, noeud 0 au "
                    "vertex)\n", par.reserve_modulo, par.reserve_reste);
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& d = F[i];
        std::fprintf(f, "%ld %d %d %.6f %.6f %.8e %.8e %d %d", d.ev, d.Z, d.A, d.incl, d.psi, d.keA, d.Q, d.n,
                     d.dL > 0.0 ? 1 : 0);
        for (int m = 0; m < d.n; ++m) std::fprintf(f, " %.6e", d.q[m]);
        std::fprintf(f, "\n");
    }
    std::fclose(f);
    std::printf("[reserve] %s/reserve.txt : %ld fragments\n", dir.c_str(), (long)F.size());
}
