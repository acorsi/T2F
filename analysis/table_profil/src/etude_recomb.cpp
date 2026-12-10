// etude_recomb.cpp : voir etude_recomb.hpp
#include "etude_recomb.hpp"
#include "etude_etape3.hpp"
#include "etude_fin.hpp"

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

void dossier(const std::string& d)
{
    struct stat st;
    if (stat(d.c_str(), &st) == 0) {
        if (!S_ISDIR(st.st_mode)) throw std::runtime_error(d + " existe mais n'est pas un dossier");
        return;
    }
    if (mkdir(d.c_str(), 0755) != 0) throw std::runtime_error("impossible de creer " + d + " : " + std::strerror(errno));
}

// tranche d'inclinaison (-1 hors bornes)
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
long cle_don(int ii, int n, int Z, bool ral)
{
    return (((long)ii * 1000 + n) * 1000 + Z) * 2 + (ral ? 1 : 0);
}

// troncature de fin, meme regle que la reco ("prod_refine 3") : coupure au premier noeud <= 0 apres le maximum,
// et tout ce qui suit ; renvoie le nombre de noeuds retires
int tronquer(EtudeFrag& h)
{
    int imax = 0;
    for (int m = 1; m < h.n; ++m)
        if (h.q[m] > h.q[imax]) imax = m;
    int nc = h.n;
    for (int m = imax + 1; m < h.n; ++m)
        if (h.q[m] <= 0.0) { nc = m; break; }
    const int retires = h.n - nc;
    if (retires > 0) {
        h.n = nc;
        h.q.resize(nc);
        h.x.resize(nc);
        h.mun.resize(nc);
        h.b.resize(nc);
        h.r.resize(nc);
        h.e.resize(nc);
    }
    return retires;
}

// fin des profils d'une population : une ligne par profil
//   tranche  n (final)  n_cible  rallonge  dernier noeud / maximum
void ecrire_fin(const std::vector<EtudeFrag>& P, const std::vector<int>& n_cible, const std::vector<double>& ei,
                const std::string& d)
{
    const std::string path = d + "/fin_profils.txt";
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    std::fprintf(f, "# etape 5 : fin des profils\n# colonnes : tranche n n_cible rallonge q_dernier/q_max\n");
    for (size_t i = 0; i < P.size(); ++i) {
        const EtudeFrag& h = P[i];
        double qm = 0.0;
        for (int m = 0; m < h.n; ++m)
            if (h.q[m] > qm) qm = h.q[m];
        std::fprintf(f, "%d %d %d %d %.6f\n", tranche(ei, h.incl), h.n, n_cible.empty() ? h.n : n_cible[i],
                     h.dL > 0.0 ? 1 : 0, qm > 0.0 ? h.q[h.n - 1] / qm : NaN);
    }
    std::fclose(f);
}

// test de memorisation : une cible echantillonnee
struct Memo {
    int tranche, n, classe;
    double nn_reel;   // cible reelle (paire) - plus proche donneur de sa classe
    double nn_gen;    // profil genere - plus proche donneur de la classe
    double hasard;    // cible reelle - donneur de la classe tire au hasard
    double pri;       // profil genere - son donneur principal
};

// d2 = moyenne sur les n premiers noeuds de (a - b)^2
double dist2(const std::vector<double>& a, const std::vector<double>& b, int n)
{
    double s = 0.0;
    for (int m = 0; m < n; ++m) { const double d = a[m] - b[m]; s += d * d; }
    return n > 0 ? s / n : 0.0;
}

double quantile(std::vector<double> v, double p)
{
    if (v.empty()) return NaN;
    std::sort(v.begin(), v.end());
    return v[(size_t)(p * (v.size() - 1))];
}

void ecrire_memo(const std::string& path, const std::string& var, const std::vector<Memo>& M)
{
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    std::fprintf(f, "# test de memorisation, variante %s : distances d2 = moyenne sur les noeuds de (e1 - e2)^2\n", var.c_str());
    std::fprintf(f, "# colonnes : tranche n taille_classe nn_reel nn_gen hasard principal\n");
    std::vector<double> vr, vg, vh, vp;
    for (size_t i = 0; i < M.size(); ++i) {
        std::fprintf(f, "%d %d %d %.5f %.5f %.5f %.5f\n", M[i].tranche, M[i].n, M[i].classe, M[i].nn_reel, M[i].nn_gen,
                     M[i].hasard, M[i].pri);
        vr.push_back(M[i].nn_reel);
        vg.push_back(M[i].nn_gen);
        vh.push_back(M[i].hasard);
        vp.push_back(M[i].pri);
    }
    std::fclose(f);
    const double q5 = quantile(vr, 0.05);
    long sous = 0;
    for (size_t i = 0; i < vg.size(); ++i) if (vg[i] < q5) ++sous;
    std::printf("[memorisation] %s : %ld cibles ; d2 mediane (5 %%) : reel-plus proche donneur %.3f (%.3f) ; "
                "genere-plus proche donneur %.3f (%.3f) ; reel-donneur au hasard %.3f ; genere-donneur principal %.3f ; "
                "generes sous le 5 %% des reels : %.1f %%\n", var.c_str(), (long)M.size(), quantile(vr, 0.5), q5,
                quantile(vg, 0.5), quantile(vg, 0.05), quantile(vh, 0.5), quantile(vp, 0.5),
                vg.empty() ? 0.0 : 100.0 * sous / vg.size());
}

// profil moyen (fois c) et case a la position x, comme dans etude_residus ; false si hors domaine ou case
// sans statistique
bool mu_et_case(const ZMoyenne& Mz, double x, double c, double& mu, int& b)
{
    const double tf = (x - Mz.xf[0]) / Mz.dxf;
    const long g0 = (long)std::floor(tf);
    if (g0 < 0 || g0 + 1 >= (long)Mz.xf.size()) return false;
    const double a = Mz.muf[g0], bb = Mz.muf[g0 + 1];
    if (!std::isfinite(a) || !std::isfinite(bb)) return false;
    mu = c * (a + (tf - (double)g0) * (bb - a));
    const long gb = (long)std::floor((x - Mz.xg[0]) / Mz.dx + 0.5);
    if (gb < 0 || gb >= (long)Mz.xg.size()) return false;
    if (!std::isfinite(Mz.mres[gb]) || !std::isfinite(Mz.sres[gb])) return false;
    b = (int)gb;
    return true;
}

// profils pour le test adversarial : une ligne par profil
//   cible Z A incl Q n rallonge q_0 ... q_{n-1}  (q en e-/cm, noeud 0 au vertex)
void ecrire_profils(const std::vector<EtudeFrag>& P, const std::vector<long>& id, const std::string& path)
{
    if (id.size() != P.size()) throw std::runtime_error("ecrire_profils : identifiants incoherents pour " + path);
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    std::fprintf(f, "# profils (test adversarial) : cible Z A incl(deg) Q(e-) n rallonge q_0 .. q_{n-1} (e-/cm, noeud 0 au vertex)\n");
    for (size_t i = 0; i < P.size(); ++i) {
        const EtudeFrag& h = P[i];
        std::fprintf(f, "%ld %d %d %.4f %.6e %d %d", id[i], h.Z, h.A, h.incl, h.Q, h.n, h.dL > 0.0 ? 1 : 0);
        for (int m = 0; m < h.n; ++m) std::fprintf(f, " %.6e", h.q[m]);
        std::fprintf(f, "\n");
    }
    std::fclose(f);
}

// diversite d'une variante : poids, ressemblance au donneur principal, utilisation des donneurs ;
// ecrit dans un fichier et sur la console
void ecrire_diversite(const std::string& path, const std::string& var, long n_pool, long n_div, double s_K, double s_s3,
                      double s_amax, double s_corr, const std::vector<int>& u_tot, const std::vector<int>& u_pri,
                      double n_extrap)
{
    std::vector<int> vt, vp;
    for (size_t i = 0; i < u_tot.size(); ++i) {
        if (u_tot[i] > 0) vt.push_back(u_tot[i]);
        if (u_pri[i] > 0) vp.push_back(u_pri[i]);
    }
    std::sort(vt.begin(), vt.end());
    std::sort(vp.begin(), vp.end());
    const double fx = (n_div > 0) ? n_extrap / (double)n_div : 0.0;
    double mt = 0.0, mp = 0.0;
    for (size_t i = 0; i < vt.size(); ++i) mt += vt[i];
    for (size_t i = 0; i < vp.size(); ++i) mp += vp[i];
    const double moy_t = n_pool > 0 ? mt / (double)n_pool : 0.0;
    const double moy_p = n_pool > 0 ? mp / (double)n_pool : 0.0;
    const int p99t = vt.empty() ? 0 : vt[(size_t)(0.99 * (vt.size() - 1))];
    const int p99p = vp.empty() ? 0 : vp[(size_t)(0.99 * (vp.size() - 1))];
    const int maxt = vt.empty() ? 0 : vt.back();
    const int maxp = vp.empty() ? 0 : vp.back();
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    FILE* outs[2] = {stdout, f};
    for (int o = 0; o < 2; ++o) {
        FILE* h = outs[o];
        std::fprintf(h, "[diversite] %s : %ld profils generes ; K moyen %.2f ; somme alpha^3 moyenne %.3f (asymetrie conservee) ; "
                        "alpha max moyen %.3f ; correlation e_gen / donneur principal %.3f\n",
                     var.c_str(), n_div, n_div ? s_K / n_div : 0.0, n_div ? s_s3 / n_div : 0.0,
                     n_div ? s_amax / n_div : 0.0, n_div ? s_corr / n_div : 0.0);
        std::fprintf(h, "  donneurs disponibles %ld ; utilises %ld (%.1f %%), dont comme principal %ld (%.1f %%)\n", n_pool,
                     (long)vt.size(), n_pool ? 100.0 * vt.size() / n_pool : 0.0, (long)vp.size(),
                     n_pool ? 100.0 * vp.size() / n_pool : 0.0);
        std::fprintf(h, "  utilisations par donneur : moyenne %.2f, 99 %% %d, max %d ; comme principal : moyenne %.2f, 99 %% %d, max %d\n",
                     moy_t, p99t, maxt, moy_p, p99p, maxp);
        std::fprintf(h, "  extrapole a %.0f profils generes (x %.1f) : utilisations moyenne %.1f, 99 %% %.0f, max %.0f ; "
                        "comme principal : moyenne %.1f, 99 %% %.0f, max %.0f\n",
                     n_extrap, fx, moy_t * fx, p99t * fx, maxt * fx, moy_p * fx, p99p * fx, maxp * fx);
    }
    std::fclose(f);
}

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
bool cond_matrice(const std::vector<double>& C, int n, int s0, int s1, int p0, int p1, double reg,
                  std::vector<double>& B)
{
    const int nb = p1 - p0, nf = s1 - s0;
    double dmoy = 0.0;
    for (int i = 0; i < nb; ++i) dmoy += C[(p0 + i) * n + (p0 + i)];
    dmoy /= (double)nb;
    // C_PP regularisee, factorisation de Cholesky L L^T (L dans le triangle inferieur de A)
    std::vector<double> A(nb * nb);
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j) A[i * nb + j] = C[(p0 + i) * n + (p0 + j)] + (i == j ? reg * dmoy : 0.0);
    for (int j = 0; j < nb; ++j) {
        double d = A[j * nb + j];
        for (int k = 0; k < j; ++k) d -= A[j * nb + k] * A[j * nb + k];
        if (!(d > 0.0)) return false;
        d = std::sqrt(d);
        A[j * nb + j] = d;
        for (int i = j + 1; i < nb; ++i) {
            double v = A[i * nb + j];
            for (int k = 0; k < j; ++k) v -= A[i * nb + k] * A[j * nb + k];
            A[i * nb + j] = v / d;
        }
    }
    // pour chaque noeud f de S : C_PP x = C_Pf, puis ligne f de B = x
    B.assign(nf * nb, 0.0);
    std::vector<double> y(nb);
    for (int f = 0; f < nf; ++f) {
        for (int i = 0; i < nb; ++i) {           // L y = c
            double v = C[(p0 + i) * n + (s0 + f)];
            for (int k = 0; k < i; ++k) v -= A[i * nb + k] * y[k];
            y[i] = v / A[i * nb + i];
        }
        for (int i = nb - 1; i >= 0; --i) {      // L^T x = y
            double v = y[i];
            for (int k = i + 1; k < nb; ++k) v -= A[k * nb + i] * B[f * nb + k];
            B[f * nb + i] = v / A[i * nb + i];
        }
    }
    return true;
}

// decoupage en segments depuis la fin (variante seg) : segment de longueur tiree dans [smin, smax] ; s'il reste
// au plus smax noeuds, ils forment le dernier segment (cote vertex) ; s'il en reste entre smax + 1 et
// smax + smin - 1, deux segments de longueurs dans [smin, reste - smin]. Renvoie les debuts des segments, de la fin
// vers le vertex : segment k = [deb[k], deb[k-1]) (deb[-1] = n), deb.back() = 0.
std::vector<int> decoupe(int n, int smin, int smax, std::mt19937& rng)
{
    std::vector<int> deb;
    int r = n;
    while (r > 0) {
        int L;
        if (r <= smax) L = r;
        else if (r < smax + smin) { std::uniform_int_distribution<int> U(smin, r - smin); L = U(rng); }
        else { std::uniform_int_distribution<int> U(smin, smax); L = U(rng); }
        r -= L;
        deb.push_back(r);
    }
    return deb;
}

// moments d'une distribution (moyenne, ecart-type, asymetrie, aplatissement en exces)
struct Moments {
    double s1, s2, s3, s4;
    long n;
    Moments() : s1(0), s2(0), s3(0), s4(0), n(0) {}
    void ajoute(double v) { s1 += v; s2 += v * v; s3 += v * v * v; s4 += v * v * v * v; ++n; }
    void calcule(double& m, double& sd, double& sk, double& ku) const
    {
        m = sd = sk = ku = NaN;
        if (n < 3) return;
        m = s1 / n;
        const double v = s2 / n - m * m;
        if (!(v > 0.0)) return;
        sd = std::sqrt(v);
        const double m3 = s3 / n - 3 * m * s2 / n + 2 * m * m * m;
        const double m4 = s4 / n - 4 * m * s3 / n + 6 * m * m * s2 / n - 3 * m * m * m * m;
        sk = m3 / (v * sd);
        ku = m4 / (v * v) - 3.0;
    }
};

// candidats donneurs : meme tranche, meme n, meme statut de rallonge, Z a +- dz, dz pris dans don_dz_liste (elargi
// tant qu'il y a moins de don_min candidats) ; renvoie l'indice de la largeur utilisee, ou NL (taille de
// don_dz_liste) s'il y a moins de don_k_max candidats
int candidats(const std::map<long, std::vector<size_t> >& don, const EtudeParams& par, int ii, int n, int Z, bool ral,
              std::vector<size_t>& cand, int dzmin = 0)
{
    const int NL = (int)par.don_dz_liste.size();
    int l_util = 0;
    for (int l = 0; l < NL; ++l) {
        const int dz = (int)par.don_dz_liste[l];
        cand.clear();
        for (int z = Z - dz; z <= Z + dz; ++z) {
            if (std::abs(z - Z) < dzmin) continue;        // test : donneurs de Z eloignes seulement
            std::map<long, std::vector<size_t> >::const_iterator it = don.find(cle_don(ii, n, z, ral));
            if (it != don.end()) cand.insert(cand.end(), it->second.begin(), it->second.end());
        }
        l_util = l;
        if ((int)cand.size() >= par.don_min) break;
    }
    if ((int)cand.size() < par.don_k_max) l_util = NL;
    return l_util;
}


// candidats de toutes tailles (don_n_ecart >= 0) : meme tranche, meme statut de rallonge, Z a +- dz (elargi comme
// candidats), n quelconque avec |n_donneur - n| >= ne ; renvoie l'indice de la largeur utilisee (NL = insuffisant)
int candidats_tous(const std::map<long, std::vector<size_t> >& don, const EtudeParams& par, int ii, int n, int Z,
                   bool ral, int ne, std::vector<size_t>& cand)
{
    const int NL = (int)par.don_dz_liste.size();
    int l_util = 0;
    for (int l = 0; l < NL; ++l) {
        const int dz = (int)par.don_dz_liste[l];
        cand.clear();
        for (int z = Z - dz; z <= Z + dz; ++z)
            for (int nd = 2; nd < 1000; ++nd) {
                if (par.don_n_sens < 0) { if (n - nd < ne) continue; }         // plus courts seulement
                else if (par.don_n_sens > 0) { if (nd - n < ne) continue; }    // plus longs seulement
                else if (std::abs(nd - n) < ne) continue;
                std::map<long, std::vector<size_t> >::const_iterator it = don.find(cle_don(ii, nd, z, ral));
                if (it != don.end()) cand.insert(cand.end(), it->second.begin(), it->second.end());
            }
        l_util = l;
        if ((int)cand.size() >= par.don_min) break;
    }
    if ((int)cand.size() < par.don_k_max) l_util = NL;
    return l_util;
}

// segment k d'une cible de n noeuds (debuts deb, de la fin vers le vertex) : un donneur de nd noeuds convient-il ?
// segments alignes sur la fin (tous sauf celui du vertex) : sans la zone du vertex du donneur (s0 - D >= V) ;
// segment du vertex (aligne sur le vertex) : fenetre de raccord dans le donneur et sans sa zone de fin (nd - s1 >= 11) ;
// un seul segment : meme taille. D = n - nd ; D = 0 convient toujours (alignements confondus)
bool donneur_convient(int n, int nd, const std::vector<int>& deb, int k, int V, int W)
{
    const int K = (int)deb.size();
    const int D = n - nd;
    if (K == 1) return D == 0;
    const int s0 = deb[k], s1 = (k == 0) ? n : deb[k - 1];
    if (k == K - 1 && s0 == 0) {
        const int pe = std::min(n, s1 + W);
        return pe <= nd && (D == 0 || nd - s1 >= 11);
    }
    return D == 0 || s0 - D >= V;
}

// repli pour un segment intermediaire sans donneur aligne sur la fin : segment pris dans le corps du donneur,
// [s0 + o, pe + o) dans [V, nd - 6) pour au moins un decalage o (meme regle que le placement "dans le corps")
bool donneur_convient_corps(int n, int nd, const std::vector<int>& deb, int k, int V, int W)
{
    const int K = (int)deb.size();
    if (K == 1 || k == 0 || (k == K - 1 && deb[k] == 0)) return false;
    const int s0 = deb[k], s1 = deb[k - 1];
    const int pe = std::min(n, s1 + W);
    return (nd - 6) - pe >= V - s0;
}

// ---------------------------------------------------------------------------
// normalisation "corps" (norm_corps = 1) : residu brut r = q - mu ; par case (Z), moyenne mb et ecart-type sb sur
// les noeuds du corps (indice depuis le vertex >= V = extrap_m0) ; pour m < V, facteurs du vertex par tranche :
// z = (r - mb) / sb a pour moyenne hh(m) et ecart-type g(m) ; residu normalise z' = (z - hh(m)) / g(m) (m < V), z
// sinon. Ne depend pas de la position du profil : un morceau de donneur peut etre deplace d'un indice a un autre.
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
struct CovCible {
    const std::vector<double>* Cd;
    int nd, delta, V;
    bool sous;                           // sous-matrice d'une cellule plus longue (delta <= 0) : definie positive
    int sp;                              // sous : noeuds < sp aux memes indices, noeuds >= sp alignes sur la fin
    std::vector<double> c;               // c[k], corps
    CovCible() : Cd(0), nd(0), delta(0), V(0), sous(false), sp(0) {}
    double operator()(int i, int j) const
    {
        if (delta == 0) return (*Cd)[i * nd + j];
        if (sous) {                      // i < sp : meme indice ; sinon aligne sur la fin (i - delta, delta <= 0) ;
            const int ri = (i < sp) ? i : i - delta;   // correspondance injective : sous-matrice principale
            const int rj = (j < sp) ? j : j - delta;
            return (*Cd)[ri * nd + rj];
        }
        const int ri = (i < V) ? i : ((i - delta >= V) ? i - delta : -1);
        const int rj = (j < V) ? j : ((j - delta >= V) ? j - delta : -1);
        if (ri >= 0 && rj >= 0 && ((i < V) == (j < V))) return (*Cd)[ri * nd + rj];
        const int k = std::abs(i - j);
        return k < (int)c.size() ? c[k] : 0.0;
    }
};

void cov_corps(const std::vector<double>& Cd, int nd, int V, int E, std::vector<double>& c)
{
    const int KM = 16;
    c.assign(KM, 0.0);
    for (int k = 0; k < KM; ++k) {
        double s = 0.0;
        long n = 0;
        for (int p = V; p + k <= nd - 1 - E; ++p) { s += Cd[p * nd + p + k]; ++n; }
        c[k] = n > 0 ? s / n : 0.0;
    }
}

// pente du residu normalise en position de fin pour le noeud m d'un profil de n noeuds du Z : noeuds du vertex (m < V)
// et de fin (k = n - 1 - m <= 10) mesures ; corps : interpolation lineaire entre le dernier noeud du vertex et fin-10
double c_dend(const std::map<int, std::vector<double> >& cdf, const std::map<int, std::vector<double> >& cdv, int V,
              int Z, int n, int m)
{
    std::map<int, std::vector<double> >::const_iterator itf = cdf.find(Z), itv = cdv.find(Z);
    if (itf == cdf.end() || itv == cdv.end()) return 0.0;
    const std::vector<double>& cf = itf->second;
    const std::vector<double>& cv = itv->second;
    const int kf = n - 1 - m;
    if (kf <= 10) return cf[kf];
    if (m < V) return cv[m];
    const int m1 = V - 1, m2 = n - 11;          // dernier noeud du vertex, noeud fin-10
    if (m2 <= m1) return cf[10];
    const double t = (double)(m - m1) / (double)(m2 - m1);
    return cv[V - 1] + t * (cf[10] - cv[V - 1]);
}

// distance sur les noeuds alignes sur la fin (min(na, nb) derniers noeuds)
double dist2_fin(const std::vector<double>& a, int na, const std::vector<double>& b, int nb)
{
    const int n = std::min(na, nb);
    double s = 0.0;
    for (int k = 1; k <= n; ++k) { const double d = a[na - k] - b[nb - k]; s += d * d; }
    return n > 0 ? s / n : 0.0;
}

} // namespace

void etude_recomb(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta,
                  const EtudeParams& par, const std::string& dir)
{
    const std::vector<double>& ei = par.incl_bornes;

    // --- position de la fin de chaque profil (repere de l'ancrage total), en mm le long de la trace, par rapport a la
    //     fin mediane des profils de son Z : dend = 10 A (x_fin - mediane_Z(x_fin)), x_fin = x[n-1] - delta / A
    std::vector<double> dend(F.size(), NaN);
    {
        std::map<int, std::vector<double> > xz;
        for (size_t i = 0; i < F.size(); ++i)
            if (!F[i].e.empty()) xz[F[i].Z].push_back(F[i].x[F[i].n - 1] - delta / F[i].A);
        std::map<int, double> med;
        for (std::map<int, std::vector<double> >::iterator it = xz.begin(); it != xz.end(); ++it) {
            std::vector<double>& v = it->second;
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            med[it->first] = v[v.size() / 2];
        }
        // test B : Z caches, mediane de fin extrapolee (ingredients)
        for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it)
            if (z_cache(par, it->first) && fini(it->second.xfin_ext)) med[it->first] = it->second.xfin_ext;
        for (size_t i = 0; i < F.size(); ++i)
            if (!F[i].e.empty())
                dend[i] = 10.0 * F[i].A * (F[i].x[F[i].n - 1] - delta / F[i].A - med[F[i].Z]);
    }

    // --- generateur complet (cible_complete = 1) : la cible ne fournit que Z, A, Q (donc le vertex) et
    //     l'inclinaison ; n, la position de fin et le statut de rallonge sont tires (TirageFin, comme l'etape 8) ;
    //     dend est alors repere par rapport a la fin mediane des donneurs (impairs)
    TirageFin tfin;
    if (par.cible_complete) {
        tfin.construit(F, delta, par);
        dend = tfin.dend;
    }

    // --- donneurs (evenements impairs, e complet), ranges par (tranche, n, Z, rallonge)
    std::map<long, std::vector<size_t> > don;
    std::vector<EtudeFrag> Fimp, Fpair;
    std::vector<double> dend_pair;
    std::vector<size_t> ipair;                  // indice dans F de chaque cible
    // bilan : cibles entrees (fragments retenus par la selection qui sont des cibles : pairs, ou Z caches au test B),
    //   dont sans residu (Z sans profil moyen, ancrage ou residu non calcule)
    long n_entrees = 0, n_sans_residu = 0;
    std::map<int, long> z_sans_residu;          // Z des cibles sans residu
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        // test B : cibles = fragments des Z caches (toutes parites), seules cibles ; donneurs : Z gardes impairs
        const bool zc = z_cache(par, f.Z);
        const bool est_cible = par.z_caches.empty() ? (f.ev % 2 == 0) : zc;
        if (est_cible) ++n_entrees;
        if (f.e.empty()) {
            if (est_cible) { ++n_sans_residu; ++z_sans_residu[f.Z]; }
            continue;
        }
        if (!par.z_caches.empty() && !zc && f.ev % 2 == 0) continue;
        if (!zc && f.ev % 2 == 1) {
            Fimp.push_back(f);
            const int ii = tranche(ei, f.incl);
            if (ii >= 0 && complet(f)) don[cle_don(ii, f.n, f.Z, f.dL > 0.0)].push_back(i);
        } else {
            Fpair.push_back(f);
            dend_pair.push_back(dend[i]);
            ipair.push_back(i);
        }
    }

    // --- raccord de fin : matrice B par cellule (tranche, n), estimee sur tous les donneurs de la cellule
    //     (tous Z, les deux statuts de rallonge) ; cellule absente de rac_B : raccord impossible
    std::map<long, std::vector<double> > rac_B, cel_C;   // B de la fin ; covariance complete (variante seg)
    // normalisation corps (norm_corps = 1) et covariances du residu normalise par cellule (tranche, n)
    NormCorps NC;
    std::map<long, std::vector<size_t> > celN;
    std::map<long, std::vector<double> > celP;            // covariance (vide : pas assez de donneurs)
    std::map<long, std::vector<double> > celM;            // moyenne du residu normalise par cellule (tranche, n)
    std::map<int, std::vector<double> > cdf, cdv;         // pentes en position de fin par Z : noeuds de fin, du vertex
    if (par.norm_corps) {
        construit_norm(F, M, par, NC);
        for (std::map<long, std::vector<size_t> >::const_iterator it = don.begin(); it != don.end(); ++it)
            for (size_t r = 0; r < it->second.size(); ++r) {
                const size_t i = it->second[r];
                if (!NC.ep_ok[i]) continue;
                celN[(long)tranche(ei, F[i].incl) * 1000 + F[i].n].push_back(i);
            }
        for (std::map<long, std::vector<size_t> >::const_iterator it = celN.begin(); it != celN.end(); ++it) {
            if (it->second.size() < 30) continue;
            const int n = (int)(it->first % 1000);
            std::vector<double> mo(n, 0.0);
            for (size_t r = 0; r < it->second.size(); ++r)
                for (int m = 0; m < n; ++m) mo[m] += NC.ep[it->second[r]][m];
            for (int m = 0; m < n; ++m) mo[m] /= (double)it->second.size();
            celM[it->first] = mo;
        }
        // pentes du residu normalise en position de fin (dend, mm), a KE/A fixe, par Z (groupe Z +- 2, toutes tranches) :
        // noeuds de fin k = 0..10, noeuds du vertex m < V (comme l'etape 10)
        if (par.corr_dend) {
            std::map<int, std::vector<size_t> > pz;
            for (size_t i = 0; i < F.size(); ++i)
                if (NC.ep_ok[i] && fini(dend[i]) && F[i].n >= 11 + NC.V) pz[F[i].Z].push_back(i);
            for (std::map<int, std::vector<size_t> >::const_iterator iz = pz.begin(); iz != pz.end(); ++iz) {
                std::vector<size_t> g;
                for (int z = iz->first - 2; z <= iz->first + 2; ++z) {
                    std::map<int, std::vector<size_t> >::const_iterator it = pz.find(z);
                    if (it != pz.end()) g.insert(g.end(), it->second.begin(), it->second.end());
                }
                if (g.size() < 200) continue;
                std::vector<double>& cf = cdf[iz->first];
                std::vector<double>& cv = cdv[iz->first];
                cf.assign(11, 0.0);
                cv.assign(NC.V, 0.0);
                for (int zone = 0; zone < 2; ++zone)
                    for (int k = 0; k < (zone ? NC.V : 11); ++k) {
                        double n = 0, su = 0, sv = 0, sy = 0, suu = 0, svv = 0, suv = 0, suy = 0, svy = 0;
                        for (size_t r = 0; r < g.size(); ++r) {
                            const EtudeFrag& f = F[g[r]];
                            const double u = f.keA, v = dend[g[r]];
                            const double y = zone ? NC.ep[g[r]][k] : NC.ep[g[r]][f.n - 1 - k];
                            n += 1; su += u; sv += v; sy += y; suu += u * u; svv += v * v; suv += u * v; suy += u * y; svy += v * y;
                        }
                        const double mu = su / n, mv = sv / n, my = sy / n;
                        const double Cuu = suu / n - mu * mu, Cvv = svv / n - mv * mv, Cuv = suv / n - mu * mv;
                        const double Cuy = suy / n - mu * my, Cvy = svy / n - mv * my;
                        const double det = Cuu * Cvv - Cuv * Cuv;
                        const double c = (det > 0.0) ? (Cuu * Cvy - Cuv * Cuy) / det : 0.0;
                        if (zone) cv[k] = c; else cf[k] = c;
                    }
            }
            std::printf("[norm_corps] correction de position de fin : pentes estimees pour %ld Z\n", (long)cdf.size());
        }
        std::printf("[norm_corps] corps : noeuds d'indice >= %d depuis le vertex ; facteurs du vertex g(m) (moyenne) par "
                    "tranche :\n", NC.V);
        for (size_t t = 0; t < NC.g.size(); ++t) {
            std::printf("  tranche %d :", (int)t);
            for (int m = 0; m < NC.V; ++m) std::printf(" %.2f(%+.2f)", NC.g[t][m], NC.hh[t][m]);
            std::printf("\n");
        }
    }
    long rac_cel_ok = 0, rac_cel_peu = 0, rac_cel_ko = 0;
    bool avec_seg = false;
    for (size_t iv = 0; iv < par.don_poids_liste.size(); ++iv) if (par.don_poids_liste[iv] == "seg") avec_seg = true;
    if (par.raccord_fin > 0 || avec_seg) {
        std::map<long, std::vector<size_t> > cel;
        for (std::map<long, std::vector<size_t> >::const_iterator it = don.begin(); it != don.end(); ++it) {
            const EtudeFrag& f0 = F[it->second[0]];
            const long c = (long)tranche(ei, f0.incl) * 1000 + f0.n;
            cel[c].insert(cel[c].end(), it->second.begin(), it->second.end());
        }
        for (std::map<long, std::vector<size_t> >::const_iterator it = cel.begin(); it != cel.end(); ++it) {
            const int n = (int)(it->first % 1000);
            if (n < par.raccord_fin + 2 || (int)it->second.size() < par.raccord_min) { ++rac_cel_peu; continue; }
            std::vector<double> C, B;
            covariance(F, it->second, n, C);
            if (avec_seg) cel_C[it->first] = C;
            if (par.raccord_fin == 0) { ++rac_cel_ok; continue; }
            const int nb = n - par.raccord_fin;
            if (cond_matrice(C, n, nb, n, 0, nb, par.raccord_reg, B)) { rac_B[it->first] = B; ++rac_cel_ok; }
            else ++rac_cel_ko;
        }
        std::printf("[recombinaison] raccord (raccord_fin = %d, variante seg : %s ; raccord_reg = %g, raccord_min = %d) : "
                    "cellules (tranche, n) estimees %ld, trop peu de donneurs ou trop courtes %ld, covariance non definie "
                    "positive %ld\n", par.raccord_fin, avec_seg ? "oui" : "non", par.raccord_reg, par.raccord_min,
                    rac_cel_ok, rac_cel_peu, rac_cel_ko);
    }

    // --- variantes : nombre de derniers noeuds pris du premier donneur ; memes tirages pour toutes les variantes
    const int NI = (int)ei.size() - 1;
    const int NL = (int)par.don_dz_liste.size();
    std::string txt_dz;
    for (int l = 0; l < NL; ++l) {
        char b[16];
        std::snprintf(b, sizeof(b), "%s%d", l ? ", " : "", (int)par.don_dz_liste[l]);
        txt_dz += b;
    }
    // nombre de donneurs disponibles (e complet)
    long n_pool = 0;
    for (std::map<long, std::vector<size_t> >::const_iterator it = don.begin(); it != don.end(); ++it)
        n_pool += (long)it->second.size();
    bool reel_fait = false;
    for (size_t iv = 0; iv < par.don_poids_liste.size(); ++iv) {
        const std::string var = par.don_poids_liste[iv];
        const bool copie = (var == "copie");
        std::mt19937 rng((unsigned)(par.seed + 271828));
        std::normal_distribution<double> nd(0.0, 1.0);
        std::exponential_distribution<double> ex(1.0);
        std::uniform_int_distribution<int> UK(par.don_k_min, par.don_k_max);
        std::vector<EtudeFrag> Freel, Fgen;
        long n_sans_don = 0, n_cible_ko = 0, n_court = 0, n_raccourcis = 0, n_retires = 0;
        long n_fin_ko = 0, n_mu_ko = 0;          // generateur complet : pas de fin tiree ; mu ou case non definis
        std::map<int, double> hk_r, hk_g;        // generateur complet : k = n - arrondi(L / pas), reel et genere
        Moments n_r, n_g;                        // n reel et genere (moyenne, ecart-type)
        std::vector<size_t> classe_reel;
        std::vector<int> n_cible;
        std::vector<long> id_cible;             // indice de la cible dans Fpair (le meme pour le reel et le genere)
        std::vector<int> repli_cible;           // replis utilises : 1 = cellule plus courte, 2 = segment dans le corps
        long n_cadre_ok = 0, n_cadre_ko = 0;     // repere des donneurs applique / impossible (repere de la cible garde)
        long n_rapport_ok = 0, n_rapport_ko = 0; // noeuds de fin poses par rapport / laisses tels quels (pas de rapport)
        long n_rac_ok = 0, n_rac_ko = 0;         // raccord de fin applique / impossible (fin melangee)
        double s_rac_corr = 0.0, s_rac_ecart = 0.0; // moyenne de |correction| et de |e_fin raccorde - e_fin melange|
        long n_rac_noeuds = 0;
        const bool seg = (var == "seg");
        const bool nc = par.norm_corps && seg;  // generation en normalisation corps
        const int Dn = nc ? par.taille_delta : 0;   // n de la cible - n des donneurs
        const bool varn = nc && par.don_n_ecart >= 0;   // donneurs de toutes tailles, choisis segment par segment
        long n_varn_ko = 0;                      // cibles sans donneur convenable pour un segment
        long n_hors_tranche = 0;                 // cibles d'inclinaison hors des tranches
        long n_cov_court = 0;                    // repli : cellule plus courte que la cible (pas de cellule >= n)
        long n_varn_corps = 0;                   // repli : segment intermediaire pris dans le corps d'un donneur
        int n_diag_varn = 0;                     // diagnostic imprime pour les premieres cibles sans donneur convenable
        long n_cov_ko = 0;                       // cellule plus courte : segment sans correspondance dans la cellule
        long n_diag = 0, n_diag_cible = 0;       // diagnostic des valeurs aberrantes (|e genere| > 6)
        double s_ecart_don = 0.0, s_dn_don = 0.0;  // ecart de position de fin et |n_d - n| moyens des donneurs tires
        long n_ecart_don = 0;
        long n_nc_ko = 0, n_nc_cov = 0, n_nc_off = 0, n_nc_chol = 0, n_nc_moy = 0;   // cibles sans normalisation / covariance ;
                                                 // segments sans decalage possible ; raccords impossibles
        long n_seg_ok = 0, n_seg_ko = 0, n_seg_reut = 0, n_seg_tot = 0, n_seg_ko_chol = 0;
        double s_seg_corr = 0.0;
        long n_seg_corr = 0;
        Moments jg[2][2], jr[2][2];             // [fin, corps][saut, difference seconde], genere / reel
        std::vector<std::vector<int> > jonc;     // jonctions de chaque profil genere (aligne sur Fgen)
        std::vector<int> deb;
        double s_dxs = 0.0;                      // decalage moyen (mm le long de la trace)
        // largeur de fenetre utilisee : colonne l < NL = don_dz_liste[l], colonne NL = donneurs insuffisants
        std::vector<std::vector<long> > larg_t(NI, std::vector<long>(NL + 1, 0));
        std::map<int, std::vector<long> > larg_z;
        // diversite : utilisation des donneurs (indices dans F), poids, ressemblance au donneur principal
        std::vector<int> u_tot(F.size(), 0), u_pri(F.size(), 0);
        double s_s3 = 0.0, s_amax = 0.0, s_corr = 0.0, s_K = 0.0;
        long n_div = 0;
        double s_ecart_fin = 0.0;
        // test de memorisation : cibles echantillonnees (memes cibles pour toutes les variantes)
        const size_t pas_memo = (par.memo_n > 0) ? std::max((size_t)1, Fpair.size() / (size_t)par.memo_n) : 0;
        std::vector<Memo> memo;
        std::vector<size_t> classe;
        size_t i_pri = 0;
        std::vector<size_t> cand;
        std::vector<double> eg;
        for (size_t t = 0; t < Fpair.size(); ++t) {
            const EtudeFrag& fr = Fpair[t];     // cible reelle
            const int ii = tranche(ei, fr.incl);
            if (ii < 0) { ++n_hors_tranche; continue; }
            const ZMoyenne& Mz = M.find(fr.Z)->second;
            if (!cible_ok(fr, Mz)) { ++n_cible_ko; continue; }
            // generateur complet : cible construite a partir de Z, A, Q, inclinaison et du vertex seulement
            EtudeFrag fg;
            double dt = dend_pair[t];
            if (par.cible_complete) {
                std::mt19937 rf((unsigned)(par.seed + 4242 + 7 * (unsigned)t));   // meme n pour toutes les variantes
                int ng = 0;
                double dg = 0.0;
                const long d = tfin.tire(F, ipair[t], rf, ng, dg);
                if (d < 0 || ng < 2) { ++n_fin_ko; continue; }
                fg = fr;
                fg.n = ng;
                fg.dL = F[d].dL;
                fg.x.resize(ng);
                fg.mun.resize(ng);
                fg.b.resize(ng);
                fg.q.assign(ng, 0.0);
                fg.r.assign(ng, 0.0);
                fg.e.assign(ng, 0.0);
                bool ok = true;
                for (int m = 0; m < ng && ok; ++m) {
                    fg.x[m] = fr.x[0] - m * delta / fr.A;
                    ok = mu_et_case(Mz, fg.x[m], fr.cnorm, fg.mun[m], fg.b[m]);
                }
                if (!ok) { ++n_mu_ko; continue; }
                dt = dg;
                const double Lt = tfin.L[ipair[t]];
                const int n0 = (int)std::floor(Lt / (10.0 * delta) + 0.5);
                hk_r[fr.n - n0] += 1.0;
                hk_g[ng - n0] += 1.0;
                n_r.ajoute(fr.n);
                n_g.ajoute(ng);
            }
            const EtudeFrag& f = par.cible_complete ? fg : fr;   // cible vue par le generateur
            // candidats : meme tranche, meme n, meme statut de rallonge, Z a +- dz, dz pris dans don_dz_liste
            // (on elargit tant qu'il y a moins de don_min candidats) ; on garde les don_voisins plus proches en
            // position de fin
            const int l_util = varn ? candidats_tous(don, par, ii, f.n, f.Z, f.dL > 0.0, par.don_n_ecart, cand)
                                    : candidats(don, par, ii, f.n - Dn, f.Z, f.dL > 0.0, cand, par.don_dz_min);
            if (nc) {                           // donneurs dont le residu normalise est complet
                size_t w = 0;
                for (size_t r = 0; r < cand.size(); ++r) if (NC.ep_ok[cand[r]]) cand[w++] = cand[r];
                cand.resize(w);
            }
            if (larg_z.find(f.Z) == larg_z.end()) larg_z[f.Z] = std::vector<long>(NL + 1, 0);
            ++larg_t[ii][l_util];
            ++larg_z[f.Z][l_util];
            if (l_util == NL || (nc && (int)cand.size() < par.don_k_max)) { ++n_sans_don; continue; }
            classe = cand;                      // la classe entiere (avant le choix des voisins en position de fin)
            std::vector<std::pair<double, size_t> > pr(cand.size());
            for (size_t r = 0; r < cand.size(); ++r) pr[r] = std::make_pair(std::fabs(dend[cand[r]] - dt), cand[r]);
            if (par.don_fin_hasard) {           // controle : voisins tires au hasard dans la classe
                std::uniform_real_distribution<double> UH(0.0, 1.0);
                for (size_t r = 0; r < pr.size(); ++r) pr[r].first = UH(rng);
            }
            if (varn) std::sort(pr.begin(), pr.end());   // classe entiere triee (les segments y puisent)
            // les nmoy plus proches en position de fin (pour la moyenne), dont les nv plus proches (donneurs)
            const size_t nmoy = std::min(pr.size(), (size_t)par.moy_voisins);
            const size_t nv = std::min(nmoy, (size_t)par.don_voisins);
            std::nth_element(pr.begin(), pr.begin() + (nmoy - 1), pr.end());
            std::nth_element(pr.begin(), pr.begin() + (nv - 1), pr.begin() + nmoy);
            std::vector<size_t> vmoy(nmoy);
            for (size_t r = 0; r < nmoy; ++r) vmoy[r] = pr[r].second;
            cand.resize(nv);
            double ecart_fin = 0.0;
            for (size_t r = 0; r < nv; ++r) { cand[r] = pr[r].second; ecart_fin += std::fabs(dend[pr[r].second] - dt); }
            s_ecart_fin += ecart_fin / nv;
            // nombre de donneurs, donneurs distincts (tirage sans remise), poids
            const bool egal = (var == "egal2" || var == "egal23");
            int K;
            if (seg) {
                deb = decoupe(f.n, par.seg_min, par.seg_max, rng);
                // normalisation corps, allongement (Dn > 0) : le segment du vertex fait au moins V + Dn noeuds (un seul
                // vertex, suivi des noeuds ajoutes, pris chez le meme donneur) ; les segments suivants commencent donc
                // au-dela de la zone du vertex de leurs donneurs alignes sur la fin
                // (donneurs plus courts seulement, don_n_sens = -1 : meme regle avec Dn = don_n_ecart, l'ecart minimal)
                const int Dlv = varn ? ((par.don_n_sens < 0) ? par.don_n_ecart : 0) : Dn;
                if (nc && Dlv > 0) {
                    const int lv = NC.V + Dlv;
                    while (deb.size() >= 2 && deb[deb.size() - 2] < lv) {
                        const size_t j = deb.size() - 2;          // debut du segment avant celui du vertex
                        const int fin_j = (j == 0) ? f.n : deb[j - 1];
                        if (fin_j - lv >= par.seg_min) deb[j] = lv;
                        else deb.erase(deb.begin() + j);           // fusion avec le segment du vertex
                    }
                }
                K = (int)deb.size();
            }
            else if (copie) K = 1;
            else if (var == "egal2") K = 2;
            else if (var == "egal23") K = 2 + (int)(rng() % 2);
            else K = UK(rng);
            std::vector<size_t> dk(K);
            bool varn_ok = true;
            int repli = 0;                       // replis utilises pour cette cible (1 : cellule, 2 : corps)
            for (int k = 0; k < K && varn; ++k) {
                // donneurs de toutes tailles : parmi les don_voisins plus proches en position de fin qui conviennent au
                // segment et ne sont pas deja pris, un au hasard
                std::vector<size_t> el;
                for (size_t r = 0; r < pr.size() && (int)el.size() < par.don_voisins; ++r) {
                    const size_t c = pr[r].second;
                    bool pris = false;
                    for (int k2 = 0; k2 < k; ++k2) if (dk[k2] == c) pris = true;
                    if (!pris && donneur_convient(f.n, F[c].n, deb, k, NC.V, par.raccord_fen)) el.push_back(c);
                }
                if (el.empty()) {               // repli : segment intermediaire pris dans le corps d'un donneur
                    for (size_t r = 0; r < pr.size() && (int)el.size() < par.don_voisins; ++r) {
                        const size_t c = pr[r].second;
                        bool pris = false;
                        for (int k2 = 0; k2 < k; ++k2) if (dk[k2] == c) pris = true;
                        if (!pris && donneur_convient_corps(f.n, F[c].n, deb, k, NC.V, par.raccord_fen)) el.push_back(c);
                    }
                    if (!el.empty()) { ++n_varn_corps; repli |= 2; }
                }
                if (el.empty()) {
                    varn_ok = false;
                    if (n_diag_varn < 10) {         // diagnostic : pourquoi aucun donneur ne convient
                        ++n_diag_varn;
                        int nmin = 9999, nmax = -1, npris = 0;
                        for (size_t r = 0; r < pr.size(); ++r) {
                            const int nn = F[pr[r].second].n;
                            if (nn < nmin) nmin = nn;
                            if (nn > nmax) nmax = nn;
                            for (int k2 = 0; k2 < k; ++k2) if (dk[k2] == pr[r].second) ++npris;
                        }
                        std::printf("[diag_donneur] cible Z %d n %d tranche %d K %d deb", f.Z, f.n, ii, K);
                        for (int k2 = 0; k2 < K; ++k2) std::printf(" %d", deb[k2]);
                        std::printf(" | segment %d sans donneur : classe %ld donneurs (n de %d a %d), deja pris %d\n", k,
                                    (long)pr.size(), nmin, nmax, npris);
                    }
                    break;
                }
                std::uniform_int_distribution<size_t> U(0, el.size() - 1);
                dk[k] = el[U(rng)];
            }
            if (varn && !varn_ok) { ++n_varn_ko; continue; }
            if (varn)
                for (int k = 0; k < K; ++k) {
                    s_ecart_don += std::fabs(dend[dk[k]] - dt);
                    s_dn_don += std::abs(F[dk[k]].n - f.n);
                    ++n_ecart_don;
                }
            for (int k = 0; k < K && !varn; ++k) {
                if ((size_t)k >= cand.size()) {         // plus de segments que de voisins : donneur reutilise
                    dk[k] = dk[k % cand.size()];
                    ++n_seg_reut;
                    continue;
                }
                std::uniform_int_distribution<size_t> U((size_t)k, cand.size() - 1);
                const size_t j = U(rng);
                std::swap(cand[k], cand[j]);
                dk[k] = cand[k];
            }
            // moyenne de e par noeud sur les nmoy voisins, sans les donneurs tires (independante des donneurs :
            // variance du melange conservee)
            std::vector<char> est_don(nmoy, 0);
            for (size_t r = 0; r < nmoy; ++r)
                for (int k = 0; k < K; ++k) if (vmoy[r] == dk[k]) est_don[r] = 1;
            std::vector<double> emoy(f.n, 0.0);
            long nmo = 0;
            for (size_t r = 0; r < nmoy && !nc; ++r) {
                if (est_don[r]) continue;
                for (int m = 0; m < f.n; ++m) emoy[m] += F[vmoy[r]].e[m];
                ++nmo;
            }
            if (nmo > 0) for (int m = 0; m < f.n; ++m) emoy[m] /= (double)nmo;
            std::vector<double> a(K, 1.0);
            if (seg) {                           // poids = racine de la fraction des noeuds venant du donneur
                for (int k = 0; k < K; ++k) {
                    const int fin_k = (k == 0) ? f.n : deb[k - 1];
                    a[k] = std::sqrt((double)(fin_k - deb[k]) / f.n);
                }
            } else if (egal) {
                for (int k = 0; k < K; ++k) a[k] = 1.0 / std::sqrt((double)K);
            } else if (!copie) {
                double s2 = 0.0;
                for (int k = 0; k < K; ++k) {
                    double u;
                    if (var == "signe") u = nd(rng);
                    else if (var == "absnorm") u = std::fabs(nd(rng));
                    else { const double x = ex(rng); u = x * x; }
                    a[k] = u;
                    s2 += u * u;
                }
                if (!(s2 > 0.0)) { a.assign(K, 0.0); a[0] = 1.0; s2 = 1.0; }
                for (int k = 0; k < K; ++k) a[k] /= std::sqrt(s2);
            }
            eg.assign(f.n, 0.0);
            std::vector<int> jo;                 // jonctions : premier noeud du cote deja construit (vers la fin)
            bool seg_ok = false;
            if (nc) {
                // normalisation corps : segments de donneurs de n_d = n - Dn noeuds, places par un decalage o
                // (indice donneur = indice cible + o) : segment de fin aligne sur la fin (o = -Dn), segment du vertex
                // aligne sur le vertex (o = 0), segments intermediaires alignes sur la fin si possible, sinon pris
                // dans le corps d'un donneur (o tire au hasard) ; raccord sur les raccord_fen noeuds deja construits
                // les plus proches : e_S = e_d,S + C_SP C_PP^-1 (e_gen,P - e_d,P), covariance de la cible construite
                // a partir de celle des donneurs (CovCible)
                int nd = f.n - Dn;                 // cellule de covariance (tranche, nd)
                if (varn) {                         // cellule existante la plus proche de n, plus longue ou egale, nd - n >= don_n_ecart
                    int best = -1;                  // (la covariance de la cible en est une sous-matrice : definie positive) ;
                    const int sg = (par.don_n_sens < 0) ? -1 : 1;   // donneurs plus courts : cellule plus courte
                    for (int d = par.don_n_ecart; d <= par.don_n_ecart + 20 && best < 0; ++d) {
                        {
                            const int nn = f.n + sg * d;
                            if (nn < 2 || nn >= 1000) continue;     // cle (tranche, n) : n < 1000
                            std::map<long, std::vector<size_t> >::const_iterator ic = celN.find((long)ii * 1000 + nn);
                            if (ic != celN.end() && (int)ic->second.size() >= par.raccord_min) best = nn;
                        }
                    }
                    // repli : aucune cellule assez peuplee de taille >= n (traces les plus longues) : cellule plus
                    // courte la plus proche (sous-matrice : les rangs eloignes sans indice propre sont exclus du raccord)
                    for (int d = 1; d <= 20 && best < 0 && sg > 0; ++d) {
                        const int nn = f.n - d;
                        if (nn < 2) break;
                        std::map<long, std::vector<size_t> >::const_iterator ic = celN.find((long)ii * 1000 + nn);
                        if (ic != celN.end() && (int)ic->second.size() >= par.raccord_min) {
                            best = nn;
                            ++n_cov_court;
                            repli |= 1;
                        }
                    }
                    if (best < 0) { ++n_nc_cov; continue; }
                    nd = best;
                }
                // taille et ecart de taille de chaque donneur
                std::vector<int> ndk(K), Dk(K);
                for (int k = 0; k < K; ++k) { ndk[k] = F[dk[k]].n; Dk[k] = f.n - ndk[k]; }
                const long cle = (long)ii * 1000 + nd;
                std::map<long, std::vector<double> >::iterator ip = celP.find(cle);
                if (ip == celP.end()) {
                    std::vector<double> C;
                    std::map<long, std::vector<size_t> >::const_iterator ic = celN.find(cle);
                    if (ic != celN.end() && (int)ic->second.size() >= par.raccord_min) {
                        std::vector<EtudeFrag> tmp;   // covariance() lit .e : copies legeres du residu normalise
                        std::vector<size_t> ids;
                        for (size_t r = 0; r < ic->second.size(); ++r) {
                            EtudeFrag x;
                            x.e = NC.ep[ic->second[r]];
                            tmp.push_back(x);
                            ids.push_back(r);
                        }
                        covariance(tmp, ids, nd, C);
                    }
                    ip = celP.insert(std::make_pair(cle, C)).first;
                }
                if (ip->second.empty()) {
                    ++n_nc_cov;
                    continue;
                }
                CovCible Ct;
                Ct.Cd = &ip->second;
                Ct.nd = nd;
                Ct.delta = f.n - nd;
                Ct.sous = varn;
                Ct.V = NC.V;
                cov_corps(ip->second, nd, NC.V, 6, Ct.c);
                const int W = par.raccord_fen;
                std::vector<int> off(K, 0);
                bool ok = true;
                for (int k = 0; k < K; ++k) {
                    const int s0 = deb[k], s1 = (k == 0) ? f.n : deb[k - 1];
                    const int pe = std::min(f.n, s1 + W);          // fin de la fenetre de raccord
                    if (k == 0) off[k] = -Dk[k];
                    else if (k == K - 1 && s0 == 0) off[k] = 0;
                    else if (Dk[k] == 0 || s0 - Dk[k] >= NC.V) off[k] = -Dk[k];
                    else {
                        // dans le corps d'un donneur : [s0 + o, pe + o) dans [V, nd - 6)
                        const int ndc = varn ? std::min(nd, ndk[k]) : nd;   // donneurs de toutes tailles : le sien
                        const int omin = NC.V - s0, omax = (ndc - 6) - pe;
                        if (omax < omin) { ok = false; ++n_nc_off; break; }
                        std::uniform_int_distribution<int> U(omin, omax);
                        off[k] = U(rng);
                    }
                    if (s0 + off[k] < 0 || pe + off[k] > ndk[k]) { ok = false; ++n_nc_off; break; }
                }
                // residus des donneurs centres sur la moyenne de leur cellule (tranche, nd) ; moyenne de la cible
                // (tranche, n) : si Dn != 0, extrapolee lineairement en n a partir des cellules nd, nd -/+ 1, nd -/+ 2
                // (du cote oppose a la cible ; la cellule de la cible n'est jamais utilisee), noeud par noeud aligne
                // sur le vertex (m < V) ou sur la fin (m >= V)
                std::vector<double> mt(f.n, 0.0);
                std::vector<std::vector<double> > cen(K);
                if (ok && !par.centrage_n) {        // sans centrage : residus des donneurs tels quels
                    for (int k = 0; k < K; ++k) cen[k] = NC.ep[dk[k]];
                    // correction de position de fin : z' - c(noeud) dend du donneur ; la cible recoit + c(noeud) dend cible
                    if (par.corr_dend) {
                        for (int k = 0; k < K; ++k) {
                            const EtudeFrag& fd = F[dk[k]];
                            for (int m = 0; m < ndk[k]; ++m) cen[k][m] -= c_dend(cdf, cdv, NC.V, fd.Z, ndk[k], m) * dend[dk[k]];
                        }
                        for (int m = 0; m < f.n; ++m) mt[m] = c_dend(cdf, cdv, NC.V, f.Z, f.n, m) * dt;
                    }
                } else if (ok) {
                    std::map<long, std::vector<double> >::const_iterator imd = celM.find((long)ii * 1000 + nd);
                    if (imd == celM.end()) { ok = false; ++n_nc_moy; }
                    else {
                        for (int k = 0; k < K; ++k) {
                            cen[k] = NC.ep[dk[k]];
                            for (int m = 0; m < nd; ++m) cen[k][m] -= imd->second[m];
                        }
                        const int sens = (Dn > 0) ? -1 : 1;
                        for (int m = 0; m < f.n; ++m) {
                            double sx = 0, sy = 0, sxx = 0, sxy = 0;
                            int np = 0;
                            for (int u = 0; u < 3 && Dn != 0; ++u) {
                                const int nn = nd + sens * u;
                                std::map<long, std::vector<double> >::const_iterator ic = celM.find((long)ii * 1000 + nn);
                                if (ic == celM.end()) continue;
                                int src;
                                if (m < NC.V) src = m;
                                else { const int kf = f.n - 1 - m; src = nn - 1 - kf; if (src < NC.V) continue; }
                                const double y = ic->second[src];
                                sx += nn; sy += y; sxx += (double)nn * nn; sxy += nn * y;
                                ++np;
                            }
                            if (Dn == 0 || np == 0) {
                                const int src = (m < NC.V) ? m : m - Dn;
                                mt[m] = (src >= 0 && src < nd) ? imd->second[src] : 0.0;
                            } else if (np == 1) {
                                mt[m] = sy;
                            } else {
                                const double den = np * sxx - sx * sx;
                                const double pente = (den != 0.0) ? (np * sxy - sx * sy) / den : 0.0;
                                mt[m] = (sy - pente * sx) / np + pente * f.n;
                            }
                        }
                    }
                }
                // diagnostic : origine de chaque noeud (segment, indice chez le donneur, correction du raccord)
                std::vector<int> o_k(f.n, -1), o_md(f.n, -1);
                std::vector<double> o_c(f.n, 0.0);
                if (ok) {
                    const std::vector<double>& e0 = cen[0];
                    for (int m = deb[0]; m < f.n; ++m) { eg[m] = e0[m + off[0]]; o_k[m] = 0; o_md[m] = m + off[0]; }
                    std::vector<double> Cs, B;
                    for (int k = 1; k < K && ok; ++k) {
                        const int s0 = deb[k], s1 = deb[k - 1];
                        const int nS = s1 - s0, pe = std::min(f.n, s1 + W), nP = pe - s1;
                        // noeuds deja construits au-dela de la fenetre : pris un a un (ils portent les correlations a
                        // longue portee du profil) ; chez le donneur, alignes sur la fin (indice - Dn) ; les noeuds
                        // inseres (sans correspondant chez le donneur) sont exclus
                        // (et au-dela de la fenetre chez le donneur : pas de noeud pris deux fois)
                        std::vector<int> lo;
                        // cellule plus courte (sous-matrice, delta > 0) : correspondance injective -> noeuds lointains
                        // sans indice propre dans la cellule exclus (segment du vertex : jj - delta >= pe ; autres : >= 0)
                        const bool segv = (k == K - 1 && s0 == 0);
                        const int dc = (varn && Ct.delta > 0) ? Ct.delta : 0;
                        if (dc > 0 && (segv ? pe > nd : s0 - dc < 0)) { ok = false; ++n_cov_ko; break; }
                        for (int jj = pe; jj < f.n; ++jj) {
                            const int jd = jj - Dk[k];
                            if (dc > 0 && jj - dc < (segv ? pe : 0)) continue;
                            if (jd >= NC.V && jd < ndk[k] && jd >= pe + off[k]) lo.push_back(jj);
                        }
                        const int nL = (int)lo.size();
                        const int nPL = nP + nL, nT = nS + nPL;
                        std::vector<int> id(nT);         // indice cible de chaque ligne
                        for (int a2 = 0; a2 < nS + nP; ++a2) id[a2] = s0 + a2;
                        for (int a2 = 0; a2 < nL; ++a2) id[nS + nP + a2] = lo[a2];
                        // sous-matrice : segment du vertex et sa fenetre aux memes indices (le saut d'indices tombe
                        // au-dela de la fenetre, entre noeuds peu correles) ; autres segments : tout aligne sur la fin
                        Ct.sp = (k == K - 1 && s0 == 0) ? pe : 0;
                        Cs.assign(nT * nT, 0.0);
                        for (int a2 = 0; a2 < nT; ++a2)
                            for (int b2 = 0; b2 < nT; ++b2) Cs[a2 * nT + b2] = Ct(id[a2], id[b2]);
                        bool okc = false;
                        double reg = par.raccord_reg;
                        for (int essai = 0; essai < 3 && !okc; ++essai, reg *= 10.0)
                            okc = cond_matrice(Cs, nT, 0, nS, nS, nT, reg, B);
                        if (!okc) { ok = false; ++n_nc_chol; break; }
                        const std::vector<double>& ed = cen[k];
                        const int o = off[k];
                        std::vector<double> dp(nPL);     // ecarts genere - donneur sur les noeuds de conditionnement
                        for (int a2 = 0; a2 < nP; ++a2) dp[a2] = eg[s1 + a2] - ed[s1 + a2 + o];
                        for (int a2 = 0; a2 < nL; ++a2) dp[nP + a2] = eg[lo[a2]] - ed[lo[a2] - Dk[k]];
                        for (int i2 = 0; i2 < nS; ++i2) {
                            double c = 0.0;
                            for (int a2 = 0; a2 < nPL; ++a2) c += B[i2 * nPL + a2] * dp[a2];
                            eg[s0 + i2] = ed[s0 + i2 + o] + c;
                            o_k[s0 + i2] = k; o_md[s0 + i2] = s0 + i2 + o; o_c[s0 + i2] = c;
                            s_seg_corr += std::fabs(c);
                            ++n_seg_corr;
                        }
                        jo.push_back(s1);
                    }
                }
                if (!ok) continue;
                {
                    // diagnostic : noeuds |e genere| > 6 ; on imprime les 40 premiers (noeud le pire de la cible)
                    int mw = -1;
                    for (int m = 0; m < f.n; ++m) {
                        if (std::fabs(eg[m]) <= 6.0) continue;
                        ++n_diag;
                        if (mw < 0 || std::fabs(eg[m]) > std::fabs(eg[mw])) mw = m;
                    }
                    if (mw >= 0) {
                        ++n_diag_cible;
                        if (n_diag_cible <= 40) {
                            const int k = o_k[mw], md = o_md[mw];
                            const EtudeFrag& fd = F[dk[k]];
                            const int bd = (md >= 0 && md < fd.n) ? fd.b[md] : -1;
                            const int bt = f.b[mw];
                            const std::vector<double>& sbd = NC.sb[fd.Z];
                            const std::vector<double>& sbt = NC.sb[f.Z];
                            std::printf("[diag_saut] cible Z %d n %d tranche %d K %d deb", f.Z, f.n, ii, K);
                            for (int kk = 0; kk < K; ++kk) std::printf(" %d", deb[kk]);
                            std::printf(" | noeud %d (fin-%d) e %.2f = donneur %.2f + raccord %.2f | segment %d, donneur Z %d "
                                        "n %d D %d indice %d (fin-%d), r donneur %.4g | case donneur %d sb %.4g, case cible %d "
                                        "sb %.4g\n", mw, f.n - 1 - mw, eg[mw], NC.ep[dk[k]][md], o_c[mw], k, fd.Z, fd.n,
                                        f.n - fd.n, md, fd.n - 1 - md, fd.r[md], bd,
                                        (bd >= 0 && bd < (int)sbd.size()) ? sbd[bd] : -1.0, bt,
                                        (bt >= 0 && bt < (int)sbt.size()) ? sbt[bt] : -1.0);
                        }
                    }
                }
                for (int m = 0; m < f.n; ++m) eg[m] += mt[m];
                seg_ok = true;
                ++n_seg_ok;
                n_seg_tot += K;
            } else if (seg) {
                // segments copies de leur donneur, de la fin vers le vertex ; chaque segment raccorde a tout ce qui
                // est deja construit : e_S = e_d,S + C_SP C_PP^-1 (e_gen,P - e_d,P), P = [fin du segment, n)
                std::map<long, std::vector<double> >::const_iterator itc = cel_C.find((long)ii * 1000 + f.n);
                if (itc != cel_C.end()) {
                    seg_ok = true;
                    const std::vector<double>& e0 = F[dk[0]].e;
                    for (int m = deb[0]; m < f.n; ++m) eg[m] = e0[m];
                    std::vector<double> B;
                    for (int k = 1; k < K && seg_ok; ++k) {
                        const int s0 = deb[k], s1 = deb[k - 1];
                        if (!cond_matrice(itc->second, f.n, s0, s1, s1, f.n, par.raccord_reg, B)) {
                            seg_ok = false;
                            ++n_seg_ko_chol;
                            break;
                        }
                        const std::vector<double>& ed = F[dk[k]].e;
                        const int np = f.n - s1;
                        for (int i = 0; i < s1 - s0; ++i) {
                            double c = 0.0;
                            for (int j = 0; j < np; ++j) c += B[i * np + j] * (eg[s1 + j] - ed[s1 + j]);
                            eg[s0 + i] = ed[s0 + i] + c;
                            s_seg_corr += std::fabs(c);
                            ++n_seg_corr;
                        }
                        jo.push_back(s1);
                    }
                }
                if (seg_ok) {
                    ++n_seg_ok;
                    n_seg_tot += K;
                } else {                         // pas de covariance : copie du donneur de fin
                    ++n_seg_ko;
                    jo.clear();
                    K = 1;
                    a.assign(1, 1.0);
                    for (int m = 0; m < f.n; ++m) eg[m] = F[dk[0]].e[m];
                }
            }
            for (int m = 0; m < f.n && !seg; ++m) {
                if (copie) { eg[m] = F[dk[0]].e[m]; continue; }
                eg[m] = emoy[m];
                for (int k = 0; k < K; ++k) eg[m] += a[k] * (F[dk[k]].e[m] - emoy[m]);
            }
            // diversite : poids, donneur principal (plus gros |alpha|), correlation e_gen / e du principal
            int kp = 0;
            double s3 = 0.0;
            for (int k = 0; k < K; ++k) {
                s3 += a[k] * a[k] * a[k];
                if (std::fabs(a[k]) > std::fabs(a[kp])) kp = k;
            }
            if (seg) kp = 0;                     // seg : le principal est le donneur du segment de fin
            // raccord de fin : les raccord_fin derniers noeuds du donneur principal, corriges de ce que le corps
            // melange predit pour eux : e_fin = e1_fin + B (e_corps_gen - e1_corps)
            bool rac = seg;                      // seg : dernier noeud par le rapport du donneur de fin
            if (par.raccord_fin > 0 && !copie && !seg) {
                std::map<long, std::vector<double> >::const_iterator itb = rac_B.find((long)ii * 1000 + f.n);
                if (itb == rac_B.end()) {
                    ++n_rac_ko;
                } else {
                    const std::vector<double>& B = itb->second;
                    const std::vector<double>& e1 = F[dk[kp]].e;
                    const int nf = par.raccord_fin, nb = f.n - nf;
                    std::vector<double> ef(nf);
                    for (int j = 0; j < nf; ++j) {
                        double c = 0.0;
                        for (int i = 0; i < nb; ++i) c += B[j * nb + i] * (eg[i] - e1[i]);
                        ef[j] = e1[nb + j] + c;
                        s_rac_corr += std::fabs(c);
                        s_rac_ecart += std::fabs(ef[j] - eg[nb + j]);
                        ++n_rac_noeuds;
                    }
                    for (int j = 0; j < nf; ++j) eg[nb + j] = ef[j];
                    rac = true;
                    ++n_rac_ok;
                }
            }
            {
                // correlation sur les noeuds alignes sur la fin (indice donneur = indice cible - Dn)
                const std::vector<double>& ep = nc ? NC.ep[dk[kp]] : F[dk[kp]].e;
                const int Dp = f.n - F[dk[kp]].n;
                const int m_deb = std::max(0, Dp);
                const int nn = f.n - m_deb;
                double mx = 0.0, my = 0.0;
                for (int m = m_deb; m < f.n; ++m) { mx += eg[m]; my += ep[m - Dp]; }
                mx /= nn; my /= nn;
                double sxy = 0.0, sxx = 0.0, syy = 0.0;
                for (int m = m_deb; m < f.n; ++m) {
                    sxy += (eg[m] - mx) * (ep[m - Dp] - my);
                    sxx += (eg[m] - mx) * (eg[m] - mx);
                    syy += (ep[m - Dp] - my) * (ep[m - Dp] - my);
                }
                s_corr += (sxx > 0.0 && syy > 0.0) ? sxy / std::sqrt(sxx * syy) : 1.0;
            }
            s_s3 += s3;
            s_amax += std::fabs(a[kp]);
            s_K += K;
            ++n_div;
            for (int k = 0; k < K; ++k) ++u_tot[dk[k]];
            ++u_pri[dk[kp]];
            i_pri = dk[kp];
            // repere du profil genere : celui de la cible (cadre_donneur = 0), ou celui-ci decale pour que la fin
            // soit a la position de fin des donneurs (cadre_donneur = 1 : moyenne des dend ponderee par alpha^2)
            EtudeFrag h = f;
            if (par.cadre_donneur) {
                double dref = 0.0, sa2 = 0.0;
                for (int k = 0; k < K; ++k) { dref += a[k] * a[k] * dend[dk[k]]; sa2 += a[k] * a[k]; }
                dref /= sa2;
                const double dxs = (dref - dt) / (10.0 * f.A);
                std::vector<double> xs(f.n), ms(f.n);
                std::vector<int> bs(f.n);
                bool ok = true;
                for (int m = 0; m < f.n && ok; ++m) {
                    xs[m] = f.x[m] + dxs;
                    ok = mu_et_case(Mz, xs[m], f.cnorm, ms[m], bs[m]);
                }
                if (ok) {
                    h.x = xs;
                    h.mun = ms;
                    h.b = bs;
                    ++n_cadre_ok;
                    s_dxs += std::fabs(dxs) * 10.0 * f.A;
                } else {
                    ++n_cadre_ko;
                }
            }
            // profil genere : valeurs negatives mises a 0, puis troncature de fin comme la reco
            bool q_ok = true;
            for (int m = 0; m < f.n; ++m) {
                const int b = h.b[m];
                double v;
                if (nc) {                       // normalisation corps : r = mb + sb (hh + g z') au vertex, mb + sb z'
                    const std::vector<double>& mb = NC.mb[f.Z];
                    const std::vector<double>& sb = NC.sb[f.Z];
                    if (b < 0 || b >= (int)mb.size() || !fini(mb[b])) { q_ok = false; break; }
                    const double z = (m < NC.V) ? NC.hh[ii][m] + NC.g[ii][m] * eg[m] : eg[m];
                    v = h.mun[m] + mb[b] + sb[b] * z;
                } else {
                    v = h.mun[m] + Mz.mres[b] + Mz.sres[b] * eg[m];
                }
                if (v < 0.0) v = 0.0;
                h.q[m] = v;
            }
            if (!q_ok) { ++n_nc_ko; continue; }
            // fin_rapport derniers noeuds : q[m] = r * q[m-1], du plus interieur vers le dernier ; log r combine comme e :
            // log r = moyenne des voisins + somme_k alpha_k (log r_k - moyenne) (moyenne et dispersion conservees ;
            // copie : log r du donneur)
            for (int m = f.n - par.fin_rapport; m < f.n; ++m) {
                if (m < 1) continue;
                const int kf = f.n - m;         // rang depuis la fin ; indice chez un profil de n' noeuds : n' - kf
                double ml = 0.0;
                long nl = 0;
                for (size_t r = 0; r < nmoy; ++r) {
                    if (est_don[r]) continue;
                    const std::vector<double>& qv = F[vmoy[r]].q;
                    const int md = F[vmoy[r]].n - kf;
                    if (md < 1) continue;
                    if (qv[md] > 0.0 && qv[md - 1] > 0.0) { ml += std::log(qv[md] / qv[md - 1]); ++nl; }
                }
                if (nl == 0) { ++n_rapport_ko; continue; }
                ml /= (double)nl;
                double lr = ml;
                bool ok = false;
                if (rac) {                       // fin raccordee : rapport du donneur principal seul
                    const std::vector<double>& qd = F[dk[kp]].q;
                    const int md = F[dk[kp]].n - kf;
                    if (md >= 1 && qd[md] > 0.0 && qd[md - 1] > 0.0) { lr = std::log(qd[md] / qd[md - 1]); ok = true; }
                }
                for (int k = 0; k < K && !rac; ++k) {
                    const std::vector<double>& qd = F[dk[k]].q;
                    const int md = F[dk[k]].n - kf;
                    if (md >= 1 && qd[md] > 0.0 && qd[md - 1] > 0.0) {
                        lr += a[k] * (std::log(qd[md] / qd[md - 1]) - ml);
                        ok = true;
                    }
                }
                if (ok) { h.q[m] = std::exp(lr) * h.q[m - 1]; ++n_rapport_ok; }
                else ++n_rapport_ko;
            }
            const int retires = tronquer(h);
            if (h.n < 2) { ++n_court; continue; }
            if (retires > 0) { ++n_raccourcis; n_retires += retires; }
            double Qg = 0.0;
            for (int m = 0; m < h.n; ++m) Qg += (m == 0 ? 0.5 * delta : delta) * h.q[m];
            if (Qg > 0.0)
                for (int m = 0; m < h.n; ++m) h.q[m] *= f.Q / Qg;
            // residus dans le repere du profil genere
            for (int m = 0; m < h.n; ++m) {
                const int b = h.b[m];
                h.r[m] = h.q[m] - h.mun[m];
                h.e[m] = (h.r[m] - Mz.mres[b]) / Mz.sres[b];
            }
            if (seg) {
                // jonctions : saut e[b] - e[b-1] et difference seconde e[b+1] - 2 e[b] + e[b-1], genere et cible
                // reelle a la meme distance de la fin (br = n_reel - (n_genere - b) ; br = b si les n sont egaux) ;
                // jonction la plus proche de la fin a part
                std::vector<int> jg_h;
                for (size_t k = 0; k < jo.size(); ++k) {
                    const int b = jo[k];
                    if (b < 1 || b >= h.n) continue;
                    jg_h.push_back(b);
                    const int br = fr.n - (h.n - b);
                    if (br < 1 || br >= fr.n) continue;
                    const int c = (k == 0) ? 0 : 1;
                    jg[c][0].ajoute(h.e[b] - h.e[b - 1]);
                    jr[c][0].ajoute(fr.e[br] - fr.e[br - 1]);
                    if (b + 1 < h.n && br + 1 < fr.n) {
                        jg[c][1].ajoute(h.e[b + 1] - 2.0 * h.e[b] + h.e[b - 1]);
                        jr[c][1].ajoute(fr.e[br + 1] - 2.0 * fr.e[br] + fr.e[br - 1]);
                    }
                }
                jonc.push_back(jg_h);
            }
            if (pas_memo > 0 && t % pas_memo == 0) {
                // (classe de reference vide, possible pour un Z cache : pas de test pour cette cible)
                // distances d2 = moyenne sur les noeuds de (e1 - e2)^2, sur les noeuds du profil genere
                // (tous les noeuds de la cible s'il n'a pas ete raccourci)
                // generateur complet : la reference reelle utilise la classe de la cible reelle (son n, sa rallonge)
                if (par.cible_complete || Dn != 0 || varn) candidats(don, par, ii, fr.n, fr.Z, fr.dL > 0.0, classe_reel);
                else classe_reel = classe;
                if (Dn != 0 || varn) classe = classe_reel;   // le genere compare aux profils reels de sa taille
                if (!classe_reel.empty() || !classe.empty()) {
                Memo mm;
                mm.tranche = ii;
                mm.n = fr.n;
                mm.classe = (int)classe.size();
                mm.nn_reel = 1e300;
                mm.nn_gen = 1e300;
                for (size_t r = 0; r < classe_reel.size(); ++r) {
                    const double a1 = dist2(fr.e, F[classe_reel[r]].e, fr.n);
                    if (a1 < mm.nn_reel) mm.nn_reel = a1;
                }
                for (size_t r = 0; r < classe.size(); ++r) {
                    const double a2 = dist2(h.e, F[classe[r]].e, h.n);
                    if (a2 < mm.nn_gen) mm.nn_gen = a2;
                }
                if (classe_reel.empty()) classe_reel = classe;
                std::uniform_int_distribution<size_t> UR(0, classe_reel.size() - 1);
                std::mt19937 rr((unsigned)(par.seed + 31 * t + 7));       // meme tirage pour toutes les variantes
                mm.hasard = dist2(fr.e, F[classe_reel[UR(rr)]].e, fr.n);
                mm.pri = dist2_fin(h.e, h.n, F[i_pri].e, F[i_pri].n);
                memo.push_back(mm);
                }
            }
            Fgen.push_back(h);
            Freel.push_back(fr);
            n_cible.push_back(f.n);          // n avant troncature (tire en generateur complet)
            id_cible.push_back((long)t);
            repli_cible.push_back(repli);
        }
        std::printf("[recombinaison] variante %s : donneurs (evenements impairs%s) %ld profils ; cibles (%s) %ld, "
                    "generees %ld, sans assez de donneurs %ld, cible incomplete %ld ; K = %d..%d, don_dz_liste = %s, "
                    "don_voisins = %d ; ecart moyen de position de fin avec les voisins %.3f mm ; troncature de fin : "
                    "%ld profils raccourcis (%.2f %%), %ld noeuds retires, %ld trop courts (ecartes)\n", var.c_str(),
                    par.z_caches.empty() ? "" : ", Z gardes", (long)Fimp.size(),
                    par.z_caches.empty() ? "pairs" : "Z caches, toutes parites", (long)Fpair.size(), (long)Fgen.size(), n_sans_don, n_cible_ko,
                    seg ? 0 : copie ? 1 : (var == "egal2" || var == "egal23") ? 2 : par.don_k_min,
                    seg ? 0 : copie ? 1 : var == "egal2" ? 2 : var == "egal23" ? 3 : par.don_k_max,
                    txt_dz.c_str(), par.don_voisins, Fgen.empty() ? 0.0 : s_ecart_fin / (double)Fgen.size(),
                    n_raccourcis, Fgen.empty() ? 0.0 : 100.0 * n_raccourcis / (double)Fgen.size(), n_retires, n_court);
        {
            // bilan : chaque cible entree est generee ou rejetee pour une raison comptee ; sinon erreur
            const long n_rej = n_hors_tranche + n_cible_ko + n_fin_ko + n_mu_ko + n_sans_don + n_varn_ko + n_nc_cov +
                               n_nc_off + n_cov_ko + n_nc_chol + n_nc_moy + n_nc_ko + n_court;
            std::printf("[bilan] variante %s : cibles entrees %ld = generees %ld + sans residu %ld + rejetees %ld "
                        "(inclinaison hors tranches %ld, profil moyen non defini sur la cible %ld, fin non tiree %ld, "
                        "mu non defini %ld, sans assez de donneurs %ld, sans donneur convenable %ld, sans cellule de "
                        "covariance %ld, decalage impossible %ld, segment hors cellule %ld, Cholesky %ld, cellule sans "
                        "moyenne %ld, sans normalisation %ld, trop court %ld) ; replis : cellule plus courte %ld "
                        "cibles, segment pris dans le corps d'un donneur %ld segments\n", var.c_str(), n_entrees,
                        (long)Fgen.size(), n_sans_residu, n_rej, n_hors_tranche, n_cible_ko, n_fin_ko, n_mu_ko,
                        n_sans_don, n_varn_ko, n_nc_cov, n_nc_off, n_cov_ko, n_nc_chol, n_nc_moy, n_nc_ko, n_court,
                        n_cov_court, n_varn_corps);
            if (n_sans_residu > 0) {
                std::printf("[bilan] cibles sans residu par Z (Z sans profil moyen ou residu non calcule) :");
                for (std::map<int, long>::const_iterator iz = z_sans_residu.begin(); iz != z_sans_residu.end(); ++iz)
                    std::printf(" %d:%ld", iz->first, iz->second);
                std::printf("\n");
            }
            if ((long)Fgen.size() + n_sans_residu + n_rej != n_entrees || (long)Fpair.size() + n_sans_residu != n_entrees)
                throw std::runtime_error("[bilan] cibles non comptees : entrees " + std::to_string(n_entrees) +
                                         ", generees + sans residu + rejetees " +
                                         std::to_string((long)Fgen.size() + n_sans_residu + n_rej));
        }
        if (par.cible_complete) {
            double mr, sr, ar, kr, mg, sg, ag, kg;
            n_r.calcule(mr, sr, ar, kr);
            n_g.calcule(mg, sg, ag, kg);
            double Sr = 0, Sg = 0;
            for (std::map<int, double>::const_iterator it = hk_r.begin(); it != hk_r.end(); ++it) Sr += it->second;
            for (std::map<int, double>::const_iterator it = hk_g.begin(); it != hk_g.end(); ++it) Sg += it->second;
            std::printf("[complet] variante %s : fin non tiree %ld, mu ou case non definis %ld ; n reel moyenne %.3f "
                        "ecart-type %.3f ; n genere moyenne %.3f ecart-type %.3f ; k = n - arrondi(L / pas), fractions "
                        "k=-2..+2 reel / genere :", var.c_str(), n_fin_ko, n_mu_ko, mr, sr, mg, sg);
            for (int k = -2; k <= 2; ++k)
                std::printf(" %.4f/%.4f", hk_r.count(k) ? hk_r[k] / Sr : 0.0, hk_g.count(k) ? hk_g[k] / Sg : 0.0);
            std::printf("\n");
        }
        if (par.fin_rapport > 0)
            std::printf("[recombinaison] fin par rapport (%d noeud(s)) : %ld noeuds poses, %ld sans rapport valable "
                        "(laisses tels quels)\n", par.fin_rapport, n_rapport_ok, n_rapport_ko);
        if (nc)
            std::printf("[norm_corps] variante %s : taille_delta = %d (donneurs de n - %d noeuds), don_dz_min = %d, "
                        "raccord_fen = %d ; cibles ecartees : sans covariance de cellule %ld, decalage impossible %ld, "
                        "raccord impossible %ld, case sans normalisation %ld, cellule sans moyenne %ld\n", var.c_str(), Dn, Dn,
                        par.don_dz_min, par.raccord_fen, n_nc_cov, n_nc_off, n_nc_chol, n_nc_ko, n_nc_moy);
        if (nc)
            std::printf("[diag_saut] noeuds generes avec |e| > 6 : %ld, dans %ld cibles\n", n_diag, n_diag_cible);
        if (varn)
            std::printf("[norm_corps] donneurs de toutes tailles (don_n_ecart = %d, don_n_sens = %d : %s), choisis par segment "
                        "parmi les %d plus proches en position de fin%s : cibles sans donneur convenable %ld, segment hors de la "
                        "cellule de covariance %ld ; donneurs tires : ecart moyen de position de fin %.3f mm, |n_d - n| moyen %.2f\n",
                        par.don_n_ecart, par.don_n_sens, par.don_n_sens < 0 ? "n - n_d >= don_n_ecart, plus courts" :
                        par.don_n_sens > 0 ? "n_d - n >= don_n_ecart, plus longs" : "|n_d - n| >= don_n_ecart",
                        par.don_voisins, par.don_fin_hasard ? " (tires au hasard : don_fin_hasard = 1)" : "", n_varn_ko, n_cov_ko,
                        n_ecart_don ? s_ecart_don / n_ecart_don : 0.0, n_ecart_don ? s_dn_don / n_ecart_don : 0.0);
        else if (par.don_fin_hasard)
            std::printf("[recombinaison] controle don_fin_hasard = 1 : voisins tires au hasard dans la classe (pas les plus "
                        "proches en position de fin)\n");
        if (seg) {
            std::printf("[segments] seg_min = %d, seg_max = %d : assembles %ld profils (%.2f segments en moyenne), "
                        "sans covariance de cellule %ld (copie du donneur de fin), raccord impossible %ld ; donneurs "
                        "reutilises (moins de voisins que de segments) %ld ; |correction| moyenne par noeud %.3f "
                        "(unites de e)\n", par.seg_min, par.seg_max, n_seg_ok, n_seg_ok ? (double)n_seg_tot / n_seg_ok : 0.0,
                        n_seg_ko, n_seg_ko_chol, n_seg_reut, n_seg_corr ? s_seg_corr / n_seg_corr : 0.0);
            const char* nc[2] = {"jonction de fin ", "jonctions corps "};
            const char* nq[2] = {"saut e[b]-e[b-1]       ", "difference seconde     "};
            std::printf("[jonctions] genere / reel aux memes noeuds : N, ecart-type, asymetrie, aplatissement (exces)\n");
            for (int c = 0; c < 2; ++c)
                for (int q = 0; q < 2; ++q) {
                    double mg, sg, kg, ag, mr, sr, kr, ar;
                    jg[c][q].calcule(mg, sg, kg, ag);
                    jr[c][q].calcule(mr, sr, kr, ar);
                    std::printf("  %s %s N %7ld  ecart-type %.3f / %.3f  asymetrie %+.3f / %+.3f  aplatissement %+.3f / %+.3f\n",
                                nc[c], nq[q], jg[c][q].n, sg, sr, kg, kr, ag, ar);
                }
        }
        if (par.raccord_fin > 0 && !copie && !seg)
            std::printf("[recombinaison] raccord de fin : applique a %ld profils, impossible pour %ld (fin melangee) ; "
                        "par noeud de fin : |correction| moyenne %.3f, |raccorde - melange| moyen %.3f (unites de e)\n",
                        n_rac_ok, n_rac_ko, n_rac_noeuds ? s_rac_corr / n_rac_noeuds : 0.0,
                        n_rac_noeuds ? s_rac_ecart / n_rac_noeuds : 0.0);
        if (par.cadre_donneur)
            std::printf("[recombinaison] repere des donneurs : applique a %ld profils (decalage moyen %.3f mm), "
                        "impossible pour %ld (repere de la cible garde)\n", n_cadre_ok,
                        n_cadre_ok ? s_dxs / n_cadre_ok : 0.0, n_cadre_ko);
        // largeur de fenetre utilisee : console (par tranche) et fichier (par Z)
        std::printf("[recombinaison] fenetre en Z des donneurs (don_min = %d) : cibles par largeur utilisee\n", par.don_min);
        std::printf("  tranche  ");
        for (int l = 0; l < NL; ++l) std::printf("   +-%-3d", (int)par.don_dz_liste[l]);
        std::printf("  insuffisant\n");
        for (int t = 0; t < NI; ++t) {
            std::printf("  %2.0f-%-4.0f ", ei[t], ei[t + 1]);
            for (int l = 0; l <= NL; ++l) std::printf(" %7ld", larg_t[t][l]);
            std::printf("\n");
        }
        {
            char nf[64];
            std::snprintf(nf, sizeof(nf), "/largeur_Z_%s.txt", var.c_str());
            const std::string pz = dir + nf;
            FILE* fz = std::fopen(pz.c_str(), "w");
            if (!fz) throw std::runtime_error("impossible d'ecrire " + pz);
            std::fprintf(fz, "# fenetre en Z des donneurs : cibles par Z et par largeur utilisee (don_min = %d)\n# colonnes : Z", par.don_min);
            for (int l = 0; l < NL; ++l) std::fprintf(fz, " dz%d", (int)par.don_dz_liste[l]);
            std::fprintf(fz, " insuffisant\n");
            for (std::map<int, std::vector<long> >::const_iterator it = larg_z.begin(); it != larg_z.end(); ++it) {
                std::fprintf(fz, "%d", it->first);
                for (int l = 0; l <= NL; ++l) std::fprintf(fz, " %ld", it->second[l]);
                std::fprintf(fz, "\n");
            }
            std::fclose(fz);
            std::printf("  par Z : %s\n", pz.c_str());
        }
        if (Fgen.empty()) throw std::runtime_error("etape 5 : aucun profil genere");
        if (!reel_fait) {
            const char* noms[2] = {"reel_pair", "reel_impair"};
            const std::vector<EtudeFrag>* pops[2] = {&Freel, &Fimp};
            for (int p = 0; p < 2; ++p) {
                const std::string d = dir + "/" + noms[p];
                dossier(d);
                std::printf("[recombinaison] analyse : %s (%ld profils)\n", noms[p], (long)pops[p]->size());
                etude_etape3(*pops[p], M, delta, par, d);
                ecrire_fin(*pops[p], std::vector<int>(), ei, d);
                if (p == 0) ecrire_profils(Freel, id_cible, d + "/profils.txt");
            }
            reel_fait = true;
        }
        char nom[64];
        std::snprintf(nom, sizeof(nom), "genere_%s", var.c_str());
        const std::string d = dir + "/" + nom;
        dossier(d);
        ecrire_diversite(d + "/diversite.txt", var, n_pool, n_div, s_K, s_s3, s_amax, s_corr, u_tot, u_pri, par.n_extrap);
        if (!memo.empty()) ecrire_memo(d + "/memorisation.txt", var, memo);
        std::printf("[recombinaison] analyse : %s (%ld profils)\n", nom, (long)Fgen.size());
        etude_etape3(Fgen, M, delta, par, d);
        ecrire_fin(Fgen, n_cible, ei, d);
        ecrire_profils(Fgen, id_cible, d + "/profils.txt");
        {
            const std::string pr_ = d + "/replis.txt";
            FILE* fr_ = std::fopen(pr_.c_str(), "w");
            if (!fr_) throw std::runtime_error("impossible d'ecrire " + pr_);
            std::fprintf(fr_, "# profils generes avec un repli : cible code (1 = cellule de covariance plus courte, "
                              "2 = segment pris dans le corps d'un donneur, 3 = les deux)\n");
            for (size_t i = 0; i < repli_cible.size(); ++i)
                if (repli_cible[i]) std::fprintf(fr_, "%ld %d\n", id_cible[i], repli_cible[i]);
            std::fclose(fr_);
        }
        if (seg) {
            if (jonc.size() != Fgen.size()) throw std::runtime_error("etape 5 : jonctions incoherentes");
            const std::string pj = d + "/jonctions.txt";
            FILE* fj = std::fopen(pj.c_str(), "w");
            if (!fj) throw std::runtime_error("impossible d'ecrire " + pj);
            std::fprintf(fj, "# jonctions des profils generes : cible nj b_1 .. b_nj (b : premier noeud du cote deja "
                             "construit, vers la fin ; b_1 = jonction la plus proche de la fin)\n");
            for (size_t i = 0; i < jonc.size(); ++i) {
                std::fprintf(fj, "%ld %d", id_cible[i], (int)jonc[i].size());
                for (size_t k = 0; k < jonc[i].size(); ++k) std::fprintf(fj, " %d", jonc[i][k]);
                std::fprintf(fj, "\n");
            }
            std::fclose(fj);
        }
    }
}

// residu en normalisation corps de chaque fragment (vide si non calculable) ; ok[i] = 1 si complet
void residu_norm_corps(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, const EtudeParams& par,
                       std::vector<std::vector<double> >& ep, std::vector<char>& ok)
{
    NormCorps N;
    construit_norm(F, M, par, N);
    ep.swap(N.ep);
    ok.swap(N.ep_ok);
}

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
