// commun.cpp : voir commun.hpp
#include "commun.hpp"
#include "profiles.hpp"
#include "stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ------------------------------------------------------------------ angles, evaluation
void angles_from_u(const double u[3], double delta, double pitch_cm, Angles& a)
{
    const double uxy = std::sqrt(u[0] * u[0] + u[1] * u[1]);
    const double nu = std::sqrt(uxy * uxy + u[2] * u[2]);
    const double rad = 57.29577951308232;
    if (!(nu > 0.0)) {
        a.incl = 0.0;
        a.psi = 0.0;
        a.p = delta / pitch_cm;
        return;
    }
    a.incl = rad * std::atan2(std::fabs(u[2]), uxy);
    a.psi = rad * std::atan2(std::fabs(u[0]), std::fabs(u[1]));
    a.p = delta * (uxy / nu) / pitch_cm;
}

namespace {

double interp_c(const std::vector<double>& c, const std::vector<double>& y, double x)
{
    const size_t n = c.size();
    if (n == 0) return 0.0;
    if (x <= c[0]) return y[0];
    if (x >= c[n - 1]) return y[n - 1];
    size_t j = 1;
    while (j < n - 1 && c[j] < x) ++j;
    const double h = c[j] - c[j - 1];
    const double f = (h > 0.0) ? (x - c[j - 1]) / h : 0.0;
    return y[j - 1] + f * (y[j] - y[j - 1]);
}

int motif_bin(const CommunModel& m, double incl)
{
    const int nb = (int)m.motifs.size();
    int b = 0;
    while (b < nb - 1 && incl >= m.motif_edges[b + 1]) ++b;
    return b;
}

} // namespace

double eval_fg(const std::vector<double>& c1, const std::vector<double>& f, const std::vector<double>& c2,
               const std::vector<double>& g, double x1, double x2)
{
    return interp_c(c1, f, x1) + interp_c(c2, g, x2);
}

int nearest_index(const std::vector<double>& c, double x)
{
    int best = 0;
    for (size_t i = 1; i < c.size(); ++i)
        if (std::fabs(c[i] - x) < std::fabs(c[best] - x)) best = (int)i;
    return best;
}

double q_threshold(const CommunModel& m, const Angles& a)
{
    return m.seuil_pad_e * a.p / m.delta;
}

const std::string& draw_motif(const CommunModel& m, double incl, std::mt19937& rng)
{
    const int b = motif_bin(m, incl);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const double u = U(rng);
    const std::vector<double>& c = m.motif_cum[b];
    size_t i = 0;
    while (i + 1 < c.size() && c[i] < u) ++i;
    return m.motifs[b][i];
}

double draw_v(const CommunModel& m, double incl, bool apres_zero, std::mt19937& rng)
{
    const int b = motif_bin(m, incl);
    const std::vector<double>& q = apres_zero ? m.v_apres[b] : m.v_contigu[b];
    std::uniform_real_distribution<double> U(0.0, 1.0);
    return interp_c(m.q_levels, q, U(rng));
}

// ------------------------------------------------------------------ lecture de commun.dat
namespace {

std::vector<double> read_vec(const std::vector<std::string>& t, size_t first, const std::string& key)
{
    if (t.size() < first + 1) throw std::runtime_error("commun.dat : " + key + " sans nombre de valeurs");
    const int n = std::atoi(t[first].c_str());
    if (n < 0 || t.size() < first + 1 + (size_t)n) throw std::runtime_error("commun.dat : " + key + " incomplet");
    std::vector<double> v(n);
    for (int i = 0; i < n; ++i) v[i] = std::atof(t[first + 1 + i].c_str());
    return v;
}

} // namespace

void read_commun(const std::string& path, CommunModel& m)
{
    std::ifstream in(path.c_str());
    if (!in) throw std::runtime_error("impossible de lire " + path);
    m = CommunModel();
    m.path = path;
    std::map<std::string, std::vector<double> > V;
    std::string line;
    int fmt = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::vector<std::string> t;
        std::string w;
        while (ss >> w) t.push_back(w);
        if (t.empty()) continue;
        const std::string& k = t[0];
        if (k == "format_commun") fmt = std::atoi(t.size() > 1 ? t[1].c_str() : "0");
        else if (k == "seuil_pad_e" && t.size() > 1) m.seuil_pad_e = std::atof(t[1].c_str());
        else if (k == "pad_pitch_cm" && t.size() > 1) m.pitch_cm = std::atof(t[1].c_str());
        else if (k == "delta" && t.size() > 1) m.delta = std::atof(t[1].c_str());
        else if (k == "max_lag" && t.size() > 1) m.L = std::atoi(t[1].c_str());
        else if (k == "tranche" && t.size() > 2) {
            const int j = std::atoi(t[1].c_str());
            if (j != (int)m.motifs.size()) throw std::runtime_error("commun.dat : tranches de motifs dans le desordre");
            m.motifs.push_back(std::vector<std::string>());
            m.motif_cum.push_back(std::vector<double>());
        }
        else if (k == "motif" && t.size() > 3) {
            const int j = std::atoi(t[1].c_str());
            if (j < 0 || j >= (int)m.motifs.size()) throw std::runtime_error("commun.dat : motif hors tranche");
            m.motifs[j].push_back(t[2] == "-" ? std::string() : t[2]);
            m.motif_cum[j].push_back(std::atof(t[3].c_str()));
        }
        else if ((k == "v_contigu" || k == "v_apres_zero") && t.size() > 2) {
            const int j = std::atoi(t[1].c_str());
            std::vector<std::vector<double> >& dst = (k == "v_contigu") ? m.v_contigu : m.v_apres;
            if (j != (int)dst.size()) throw std::runtime_error("commun.dat : " + k + " dans le desordre");
            dst.push_back(read_vec(t, 2, k));
        }
        else V[k] = read_vec(t, 1, k);
    }
    if (fmt != 1) throw std::runtime_error(path + " : format_commun 1 attendu");
    const char* need[] = {"incl_centres", "psi_centres", "sigma_f", "sigma_g", "vertex_f", "vertex_g", "fin_f", "fin_g",
                          "motifs_bornes", "quantiles_niveaux"};
    for (size_t i = 0; i < sizeof(need) / sizeof(need[0]); ++i)
        if (V.find(need[i]) == V.end()) throw std::runtime_error(path + " : " + need[i] + " absent");
    m.incl_c = V["incl_centres"];
    m.psi_c = V["psi_centres"];
    m.sig_f = V["sigma_f"];  m.sig_g = V["sigma_g"];
    m.vtx_f = V["vertex_f"]; m.vtx_g = V["vertex_g"];
    m.fin_f = V["fin_f"];    m.fin_g = V["fin_g"];
    m.motif_edges = V["motifs_bornes"];
    m.q_levels = V["quantiles_niveaux"];
    if (!(m.seuil_pad_e > 0.0) || !(m.pitch_cm > 0.0) || !(m.delta > 0.0) || m.L < 1)
        throw std::runtime_error(path + " : seuil_pad_e, pad_pitch_cm, delta ou max_lag absent");
    for (int k = 1; k <= m.L; ++k) {
        char kf[32], kg[32];
        std::snprintf(kf, sizeof(kf), "rho_f_%d", k);
        std::snprintf(kg, sizeof(kg), "rho_g_%d", k);
        if (V.find(kf) == V.end() || V.find(kg) == V.end()) throw std::runtime_error(path + " : " + kf + " absent");
        m.rho_f.push_back(V[kf]);
        m.rho_g.push_back(V[kg]);
    }
    const size_t nm = m.motifs.size();
    if (nm == 0 || m.motif_edges.size() != nm + 1 || m.v_contigu.size() != nm || m.v_apres.size() != nm)
        throw std::runtime_error(path + " : tranches de motifs incoherentes");
    for (size_t j = 0; j < nm; ++j)
        if (m.motifs[j].empty()) throw std::runtime_error(path + " : tranche de motifs vide");
    m.loaded = true;
}

// ------------------------------------------------------------------ profils
bool lit_position(const Prof& pr, double q_thr, double& x_lit)
{
    for (size_t j = 1; j < pr.q.size(); ++j)
        if (pr.q[j] >= q_thr) { x_lit = pr.x[j]; return true; }
    return false;
}

bool vertex_node_ratios(const Prof& pr, double r[3])
{
    const size_t n = pr.q.size();         // q[n - 1 - k] : noeud k depuis le vertex
    if (n < 9) return false;
    double m = 0.0;
    for (int k = 3; k <= 7; ++k) m += pr.q[n - 1 - k];
    m /= 5.0;
    if (!(m > 0.0)) return false;
    for (int k = 0; k < 3; ++k) r[k] = pr.q[n - 1 - k] / m;
    return true;
}

bool vertex_ratios(const Prof& pr, double& r12, double& r0m5)
{
    const size_t n = pr.q.size();         // q[n - 1] : noeud cote vertex
    if (n < 6) return false;
    const double q0 = pr.q[n - 1], q1 = pr.q[n - 2], q2 = pr.q[n - 3];
    const double m5 = (pr.q[n - 1] + pr.q[n - 2] + pr.q[n - 3] + pr.q[n - 4] + pr.q[n - 5]) / 5.0;
    if (!(q2 > 0.0) || !(m5 > 0.0)) return false;
    r12 = q1 / q2;
    r0m5 = q0 / m5;
    return true;
}

// ------------------------------------------------------------------ ajustement et fin de profil
namespace {

double tab_at(const std::vector<double>& x, const std::vector<double>& y, double xv)
{
    const size_t n = x.size();
    if (xv <= x[0]) return 0.0;                 // avant la table (cote fin de trace) : 0
    if (xv >= x[n - 1]) return y[n - 1];
    return interp_at(x, y, n, xv);
}

} // namespace

bool fit_shift_scale(const std::vector<double>& xn, const std::vector<double>& v, const std::vector<double>& xt,
                     const std::vector<double>& qt, int A, double delta, double& sh, double& g)
{
    double qmax = 0.0;
    for (size_t i = 0; i < qt.size(); ++i) if (qt[i] > qmax) qmax = qt[i];
    if (!(qmax > 0.0)) return false;
    size_t i10 = qt.size(), i90 = qt.size();
    for (size_t i = 0; i < qt.size(); ++i) {
        if (i10 == qt.size() && qt[i] >= 0.1 * qmax) i10 = i;
        if (i90 == qt.size() && qt[i] >= 0.9 * qmax) i90 = i;
    }
    if (i10 == qt.size() || i90 == qt.size()) return false;
    const double dxn = delta / A;
    const double lo = xt[i10] - 2.0 * dxn - 1.0 / A, hi = xt[i90] + 2.0 * dxn + 1.0 / A;
    std::vector<double> xs, vs;
    for (size_t i = 0; i < xn.size(); ++i)
        if (xn[i] >= lo && xn[i] <= hi) { xs.push_back(xn[i]); vs.push_back(v[i]); }
    if (xs.size() < 3) return false;
    // balayage en deux temps : 41 pas sur +- 1/A, puis 21 pas sur +- 1 pas grossier autour du minimum (meme
    // resolution que 201 pas reguliers), minimum affine par une parabole
    const double D = 1.0 / A;
    double best = 0.0, step = 2.0 * D / 40.0;
    for (int pass = 0; pass < 2; ++pass) {
        const int NS = (pass == 0) ? 41 : 21;
        const double s0 = (pass == 0) ? -D : best - step;
        const double st = (pass == 0) ? step : step / 10.0;
        std::vector<double> F(NS);
        int kb = 0;
        for (int k = 0; k < NS; ++k) {
            const double sk = s0 + st * k;
            double f = 0.0;
            for (size_t i = 0; i < xs.size(); ++i) {
                const double d = vs[i] - tab_at(xt, qt, xs[i] - sk);
                f += d * d;
            }
            F[k] = f;
            if (f < F[kb]) kb = k;
        }
        best = s0 + st * kb;
        if (pass == 1 && kb > 0 && kb < NS - 1) {
            const double den = F[kb - 1] - 2.0 * F[kb] + F[kb + 1];
            if (den > 0.0) best += 0.5 * st * (F[kb - 1] - F[kb + 1]) / den;
        }
    }
    sh = best;
    double a = 0.0, b = 0.0;
    int nb = 0;
    for (size_t i = 0; i < xn.size(); ++i) {
        const double t = tab_at(xt, qt, xn[i] - sh);
        if (t >= 0.5 * qmax) { a += v[i] * t; b += t * t; ++nb; }
    }
    if (nb < 3 || !(b > 0.0)) return false;
    g = a / b;
    return true;
}

double fin_from_nodes(const std::vector<double>& xn, const std::vector<double>& v, const std::vector<double>& xt,
                      const std::vector<double>& qt, double g, double sh, int A, double q_thr, int& il)
{
    il = -1;
    for (size_t i = 0; i < v.size(); ++i) if (v[i] >= q_thr) il = (int)i;
    if (il < 0) return 0.0;
    double x_pred = xt[0];
    for (size_t j = 0; j < xt.size(); ++j)
        if (g * qt[j] >= q_thr) {
            if (j > 0 && qt[j] > qt[j - 1]) {
                const double f = (q_thr - g * qt[j - 1]) / (g * qt[j] - g * qt[j - 1]);
                x_pred = xt[j - 1] + f * (xt[j] - xt[j - 1]);
            } else {
                x_pred = xt[j];
            }
            break;
        }
    return -10.0 * A * (xn[il] - (x_pred + sh));
}

bool fin_lit_prof(const Prof& pr, const std::vector<double>& xt, const std::vector<double>& qt, double q_thr,
                  double delta, double& fin_mm)
{
    const size_t nk = pr.q.size() - 1;
    if (nk < 10) return false;
    std::vector<double> v(nk), xn(nk);
    for (size_t i = 0; i < nk; ++i) { v[i] = pr.q[nk - i]; xn[i] = pr.x[nk - i]; }
    double sh = 0.0, g = 1.0;
    if (!fit_shift_scale(xn, v, xt, qt, pr.A, delta, sh, g)) return false;
    int il;
    fin_mm = fin_from_nodes(xn, v, xt, qt, g, sh, pr.A, q_thr, il);
    return il >= 0;
}

// ------------------------------------------------------------------ tache build_commun
namespace {

struct SimpleTab {
    std::vector<double> x, q, s;
    double qmax, x_fin;
};

// table profil_Z<Z>.dat : colonnes x n q_moy sigma_loc ; en-tete : x_fin
bool read_simple_table(const std::string& path, SimpleTab& T)
{
    std::ifstream in(path.c_str());
    if (!in) return false;
    T = SimpleTab();
    T.x_fin = 0.0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            const size_t p = line.find("# x_fin = ");
            if (p == 0) T.x_fin = std::atof(line.c_str() + 10);
            continue;
        }
        std::istringstream ss(line);
        double x, n, q, s;
        if (ss >> x >> n >> q >> s) { T.x.push_back(x); T.q.push_back(q); T.s.push_back(s); }
    }
    if (T.x.size() < 3) return false;
    T.qmax = *std::max_element(T.q.begin(), T.q.end());
    return T.qmax > 0.0;
}

struct Meas {
    int Z;
    Angles an;
    double var_b, vtx, fin_lit;
    std::vector<double> rho;          // k = 1 .. L
    std::string motif;
    std::vector<double> v_c, v_a;     // valeurs 'v' / q_thr : contigues, apres zero
};

bool measure(const Prof& pr, const SimpleTab& T, double delta, double q_thr, int L, Meas& M)
{
    // noeuds depuis le vertex
    const size_t nk = pr.q.size() - 1;
    if (nk < 10) return false;
    std::vector<double> v(nk), xn(nk);
    for (size_t i = 0; i < nk; ++i) { v[i] = pr.q[nk - i]; xn[i] = pr.x[nk - i]; }
    double sh = 0.0, g = 1.0;
    if (!fit_shift_scale(xn, v, T.x, T.q, pr.A, delta, sh, g)) return false;
    std::vector<double> mu(nk), s(nk), e(nk);
    double mumax = 0.0;
    for (size_t i = 0; i < nk; ++i) {
        mu[i] = g * tab_at(T.x, T.q, xn[i] - sh);
        s[i] = tab_at(T.x, T.s, xn[i]);
        if (mu[i] > mumax) mumax = mu[i];
    }
    std::vector<int> body;
    for (size_t i = 3; i + 3 < nk; ++i)
        if (mu[i] >= 0.5 * mumax && s[i] > 0.0) body.push_back((int)i);
    if (body.size() < 6) return false;
    for (int i = 0; i < 3; ++i) if (!(s[i] > 0.0)) return false;
    for (size_t i = 0; i < nk; ++i) e[i] = (s[i] > 0.0) ? (v[i] - mu[i]) / s[i] : 0.0;
    double vb = 0.0;
    for (size_t k = 0; k < body.size(); ++k) vb += e[body[k]] * e[body[k]];
    vb /= body.size();
    if (!(vb > 0.0)) return false;
    // autocorrelation sur l'intervalle du corps, residu reduit centre
    const int lo = body.front(), hi = body.back() + 1, n = hi - lo;
    double mean = 0.0;
    for (int i = lo; i < hi; ++i) mean += e[i];
    mean /= n;
    std::vector<double> eb(n);
    for (int i = 0; i < n; ++i) eb[i] = e[lo + i] - mean;
    M.rho.assign(L, 0.0);
    for (int k = 1; k <= L; ++k) {
        if (n <= k) { M.rho[k - 1] = 0.0; continue; }
        double a = 0.0, b1 = 0.0, b2 = 0.0;
        for (int i = 0; i + k < n; ++i) { a += eb[i] * eb[i + k]; b1 += eb[i] * eb[i]; b2 += eb[i + k] * eb[i + k]; }
        M.rho[k - 1] = (b1 > 0.0 && b2 > 0.0) ? a / std::sqrt(b1 * b2) : 0.0;
    }
    M.var_b = vb;
    M.vtx = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) / 3.0 / vb;
    // fin de profil : dernier noeud >= q_thr (dernier pad allume), au-dela de sa position attendue (point ou
    // g q_moy(x - sh) atteint q_thr) : l'effet du seuil, qui depend de l'inclinaison, est ainsi retire (le
    // generateur le reproduit en coupant au meme seuil)
    int il;
    M.fin_lit = fin_from_nodes(xn, v, T.x, T.q, g, sh, pr.A, q_thr, il);
    if (il < 0) return false;
    M.motif.clear();
    M.v_c.clear();
    M.v_a.clear();
    for (size_t i = il + 1; i < nk; ++i) {
        if (v[i] > 0.0) {
            const bool after_zero = (i > (size_t)il + 1) && !(v[i - 1] > 0.0);
            (after_zero ? M.v_a : M.v_c).push_back(v[i] / q_thr);
            M.motif += 'v';
        } else {
            M.motif += '0';
        }
    }
    return true;
}

// ajustement alterne y = f(x1) + g(x2) : moyennes par tranche ; b1, b2 : tranche de chaque profil ; renvoie f, g
// (valeurs par tranche ; tranche vide : 0) ; moyenne de g ponderee par les effectifs ramenee a 0
void backfit(const std::vector<double>& y, const std::vector<int>& b1, int n1, const std::vector<int>& b2, int n2,
             std::vector<double>& f, std::vector<double>& g)
{
    f.assign(n1, 0.0);
    g.assign(n2, 0.0);
    const size_t N = y.size();
    for (int it = 0; it < 8; ++it) {
        std::vector<double> s(n1, 0.0), c(n1, 0.0);
        for (size_t i = 0; i < N; ++i) { s[b1[i]] += y[i] - g[b2[i]]; c[b1[i]] += 1.0; }
        for (int j = 0; j < n1; ++j) f[j] = (c[j] > 0.0) ? s[j] / c[j] : 0.0;
        std::vector<double> s2(n2, 0.0), c2(n2, 0.0);
        for (size_t i = 0; i < N; ++i) { s2[b2[i]] += y[i] - f[b1[i]]; c2[b2[i]] += 1.0; }
        for (int j = 0; j < n2; ++j) g[j] = (c2[j] > 0.0) ? s2[j] / c2[j] : 0.0;
    }
    std::vector<double> c2(n2, 0.0);
    for (size_t i = 0; i < N; ++i) c2[b2[i]] += 1.0;
    double gm = 0.0, cw = 0.0;
    for (int j = 0; j < n2; ++j) { gm += c2[j] * g[j]; cw += c2[j]; }
    if (cw > 0.0) {
        gm /= cw;
        for (int j = 0; j < n2; ++j) g[j] -= gm;
        for (int j = 0; j < n1; ++j) f[j] += gm;
    }
}

void write_vec(FILE* f, const char* key, const std::vector<double>& v)
{
    std::fprintf(f, "%s %d", key, (int)v.size());
    for (size_t i = 0; i < v.size(); ++i) std::fprintf(f, " %.6g", v[i]);
    std::fprintf(f, "\n");
}

std::vector<double> quantiles(std::vector<double> v, const std::vector<double>& lev)
{
    std::vector<double> out(lev.size(), 0.0);
    if (v.empty()) return out;
    std::sort(v.begin(), v.end());
    for (size_t i = 0; i < lev.size(); ++i) out[i] = percentile_sorted(v, lev[i]);
    return out;
}

std::string dir_of(const std::string& path)
{
    const size_t p = path.find_last_of('/');
    return (p == std::string::npos) ? std::string(".") : path.substr(0, p);
}

} // namespace

void run_build_commun(const RecoFile& rf, const BuildTableParams& sel_in, const NoiseCheckParams& np,
                      const CommunParams& cp)
{
    std::printf("\n=== build_commun ===\n");
    if (!rf.has_truth()) {
        std::printf("  pas de verite dans le fichier : aucun fragment etiquete, rien a faire\n");
        return;
    }
    const double delta = rf.delta();
    const int L = np.max_lag;
    BuildTableParams sel = sel_in;
    sel.one_fragment = 0;                         // les deux fragments de chaque evenement
    std::map<int, std::vector<Prof> > byZ;
    std::map<int, ZCount> cnt;
    SelectionStats st;
    collect_profiles(rf, sel, std::vector<int>(), byZ, cnt, st);
    const std::string ab_dir = dir_of(cp.output_file) + "/aberrants_commun";
    make_dir(dir_of(cp.output_file));
    std::printf("  tables : %s ; seuil d'un pad %g e- ; pas des pads %g cm ; tranches : incl %d, psi %d, motifs %d\n",
                cp.table_dir.c_str(), cp.seuil_pad_e, cp.pitch_cm, cp.n_incl, cp.n_psi, cp.n_motif);

    std::vector<Meas> all;
    std::vector<int> zs;
    for (std::map<int, std::vector<Prof> >::iterator it = byZ.begin(); it != byZ.end(); ++it) {
        const int Z = it->first;
        char path[2048];
        std::snprintf(path, sizeof(path), "%s/profil_Z%d.dat", cp.table_dir.c_str(), Z);
        SimpleTab T;
        if (!read_simple_table(path, T)) continue;
        std::vector<Prof>& profs = it->second;
        if ((long)profs.size() < (long)sel.n_min) continue;
        filter_aberrant(Z, profs, delta, np, ab_dir, "build_commun");
        long n_ok = 0;
        for (size_t r = 0; r < profs.size(); ++r) {
            Meas M;
            M.Z = Z;
            angles_from_u(profs[r].u, delta, cp.pitch_cm, M.an);
            const double q_thr = cp.seuil_pad_e * M.an.p / delta;
            if (!measure(profs[r], T, delta, q_thr, L, M)) continue;
            all.push_back(M);
            ++n_ok;
        }
        zs.push_back(Z);
        std::printf("[build_commun] Z = %2d : %ld profils mesures sur %ld\n", Z, n_ok, (long)profs.size());
    }
    const size_t N = all.size();
    if (N < 1000) throw std::runtime_error("build_commun : moins de 1000 profils mesures");

    // centrage par Z
    std::map<int, double> m_var, m_vtx;
    std::map<int, std::vector<double> > m_rho;
    std::map<int, std::vector<double> > fins;
    std::map<int, long> nz;
    for (size_t i = 0; i < N; ++i) {
        const Meas& M = all[i];
        m_var[M.Z] += M.var_b;
        m_vtx[M.Z] += M.vtx;
        if (m_rho[M.Z].empty()) m_rho[M.Z].assign(L, 0.0);
        for (int k = 0; k < L; ++k) m_rho[M.Z][k] += M.rho[k];
        fins[M.Z].push_back(M.fin_lit);
        nz[M.Z] += 1;
    }
    std::map<int, double> med_fin;
    for (std::map<int, long>::iterator it = nz.begin(); it != nz.end(); ++it) {
        const int Z = it->first;
        const double n = (double)it->second;
        m_var[Z] /= n;
        m_vtx[Z] /= n;
        for (int k = 0; k < L; ++k) m_rho[Z][k] /= n;
        med_fin[Z] = compute_stats(fins[Z]).median;
    }
    // tranches : incl en quantiles, psi egales
    std::vector<double> inc(N);
    for (size_t i = 0; i < N; ++i) inc[i] = all[i].an.incl;
    std::vector<double> sinc(inc);
    std::sort(sinc.begin(), sinc.end());
    std::vector<double> e_inc(cp.n_incl + 1);
    for (int j = 0; j <= cp.n_incl; ++j) e_inc[j] = percentile_sorted(sinc, (double)j / cp.n_incl);
    std::vector<int> b1(N), b2(N);
    for (size_t i = 0; i < N; ++i) {
        int j = 0;
        while (j < cp.n_incl - 1 && inc[i] >= e_inc[j + 1]) ++j;
        b1[i] = j;
        int k = (int)(all[i].an.psi / 90.0 * cp.n_psi);
        if (k < 0) k = 0;
        if (k >= cp.n_psi) k = cp.n_psi - 1;
        b2[i] = k;
    }
    std::vector<double> c1(cp.n_incl, 0.0), n1(cp.n_incl, 0.0), c2(cp.n_psi, 0.0), n2(cp.n_psi, 0.0);
    for (size_t i = 0; i < N; ++i) {
        c1[b1[i]] += inc[i]; n1[b1[i]] += 1.0;
        c2[b2[i]] += all[i].an.psi; n2[b2[i]] += 1.0;
    }
    for (int j = 0; j < cp.n_incl; ++j) c1[j] = (n1[j] > 0.0) ? c1[j] / n1[j] : 0.5 * (e_inc[j] + e_inc[j + 1]);
    for (int j = 0; j < cp.n_psi; ++j) c2[j] = (n2[j] > 0.0) ? c2[j] / n2[j] : 90.0 * (j + 0.5) / cp.n_psi;

    std::vector<double> y(N), sf, sg, vf, vg, ff, fg;
    for (size_t i = 0; i < N; ++i) y[i] = all[i].var_b / m_var[all[i].Z] - 1.0;
    backfit(y, b1, cp.n_incl, b2, cp.n_psi, sf, sg);
    for (size_t i = 0; i < N; ++i) y[i] = all[i].vtx / m_vtx[all[i].Z] - 1.0;
    backfit(y, b1, cp.n_incl, b2, cp.n_psi, vf, vg);
    for (size_t i = 0; i < N; ++i) y[i] = all[i].fin_lit - med_fin[all[i].Z];
    backfit(y, b1, cp.n_incl, b2, cp.n_psi, ff, fg);
    std::vector<std::vector<double> > rf_k(L), rg_k(L);
    for (int k = 0; k < L; ++k) {
        for (size_t i = 0; i < N; ++i) y[i] = all[i].rho[k] - m_rho[all[i].Z][k];
        backfit(y, b1, cp.n_incl, b2, cp.n_psi, rf_k[k], rg_k[k]);
    }

    // motifs par tranche d'inclinaison (quantiles)
    std::vector<double> e_m(cp.n_motif + 1);
    for (int j = 0; j <= cp.n_motif; ++j) e_m[j] = percentile_sorted(sinc, (double)j / cp.n_motif);
    e_m[0] = 0.0;
    e_m[cp.n_motif] = 90.0;
    std::vector<double> lev(cp.n_quant);
    for (int j = 0; j < cp.n_quant; ++j) lev[j] = (double)j / (cp.n_quant - 1);
    std::vector<std::map<std::string, long> > cnt_m(cp.n_motif);
    std::vector<std::vector<double> > vc(cp.n_motif), va(cp.n_motif);
    std::vector<long> nb_m(cp.n_motif, 0);
    for (size_t i = 0; i < N; ++i) {
        int j = 0;
        while (j < cp.n_motif - 1 && inc[i] >= e_m[j + 1]) ++j;
        cnt_m[j][all[i].motif] += 1;
        nb_m[j] += 1;
        vc[j].insert(vc[j].end(), all[i].v_c.begin(), all[i].v_c.end());
        va[j].insert(va[j].end(), all[i].v_a.begin(), all[i].v_a.end());
    }

    // ecriture
    FILE* f = std::fopen(cp.output_file.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + cp.output_file);
    std::fprintf(f, "# commun.dat : partie commune du modele de generation (table_profil, tache build_commun)\n");
    std::fprintf(f, "# reco : %s ; tables : %s ; profils mesures : %ld (tous Z, deux fragments par evenement,\n",
                 sel.input_file.c_str(), cp.table_dir.c_str(), (long)N);
    std::fprintf(f, "#   garde-fou k_aberrant = %g)\n", np.k_aberrant);
    std::fprintf(f, "# Z :");
    for (size_t i = 0; i < zs.size(); ++i) std::fprintf(f, " %d", zs[i]);
    std::fprintf(f, "\n# angles : incl = atan(|uz| / racine(ux^2 + uy^2)), psi = atan2(|ux|, |uy|) (degres) ;\n");
    std::fprintf(f, "#   p = delta cos(incl) / pad_pitch_cm ; q_thr = seuil_pad_e x p / delta (e-/cm), seuil d'un pad par noeud\n");
    std::fprintf(f, "# fonctions : y(incl, psi) = f(incl) + g(psi), interpolation lineaire entre centres, bord au-dela :\n");
    std::fprintf(f, "#   sigma : variance du corps / moyenne du Z - 1 ; vertex : variance noeuds 0-2 / corps, / moyenne du Z - 1 ;\n");
    std::fprintf(f, "#   fin : dernier noeud >= q_thr au-dela de sa position attendue (g q_moy(x - sh) = q_thr), moins la mediane du Z\n");
    std::fprintf(f, "#     (mm, positif = plus loin vers la fin de trace) ;\n");
    std::fprintf(f, "#   rho_k : autocorrelation du residu reduit (corps) - moyenne du Z\n");
    std::fprintf(f, "# lignes 'cle n v1 .. vn'\n");
    std::fprintf(f, "format_commun 1\n");
    std::fprintf(f, "seuil_pad_e %.6g\npad_pitch_cm %.6g\ndelta %.6g\nmax_lag %d\n", cp.seuil_pad_e, cp.pitch_cm, delta, L);
    write_vec(f, "incl_centres", c1);
    write_vec(f, "psi_centres", c2);
    write_vec(f, "sigma_f", sf);  write_vec(f, "sigma_g", sg);
    write_vec(f, "vertex_f", vf); write_vec(f, "vertex_g", vg);
    write_vec(f, "fin_f", ff);    write_vec(f, "fin_g", fg);
    for (int k = 0; k < L; ++k) {
        char kf[32], kg[32];
        std::snprintf(kf, sizeof(kf), "rho_f_%d", k + 1);
        std::snprintf(kg, sizeof(kg), "rho_g_%d", k + 1);
        write_vec(f, kf, rf_k[k]);
        write_vec(f, kg, rg_k[k]);
    }
    std::fprintf(f, "# motifs de fin : apres le dernier noeud >= q_thr, '0' noeud nul, 'v' non nul sous le seuil ('-' : aucun\n");
    std::fprintf(f, "#   noeud) ; par tranche d'inclinaison (bornes motifs_bornes) : 'motif tranche motif probabilite_cumulee'\n");
    std::fprintf(f, "# valeurs 'v' / q_thr : quantiles aux niveaux quantiles_niveaux ; v_contigu : 'v' apres le dernier noeud\n");
    std::fprintf(f, "#   allume ou apres un 'v' ; v_apres_zero : 'v' apres un '0'\n");
    write_vec(f, "motifs_bornes", e_m);
    write_vec(f, "quantiles_niveaux", lev);
    for (int j = 0; j < cp.n_motif; ++j) {
        std::vector<std::pair<long, std::string> > srt;
        for (std::map<std::string, long>::iterator it = cnt_m[j].begin(); it != cnt_m[j].end(); ++it)
            srt.push_back(std::make_pair(-it->second, it->first));
        std::sort(srt.begin(), srt.end());
        std::fprintf(f, "tranche %d %d   # incl %.2f a %.2f deg, %ld profils\n", j, (int)srt.size(), e_m[j], e_m[j + 1], nb_m[j]);
        double cum = 0.0;
        for (size_t i = 0; i < srt.size(); ++i) {
            cum += (double)(-srt[i].first) / nb_m[j];
            if (i + 1 == srt.size()) cum = 1.0;
            std::fprintf(f, "motif %d %s %.6f\n", j, srt[i].second.empty() ? "-" : srt[i].second.c_str(), cum);
        }
        std::vector<double> qc = quantiles(vc[j], lev), qa = quantiles(va[j].empty() ? vc[j] : va[j], lev);
        std::fprintf(f, "v_contigu %d", j);
        write_vec(f, "", qc);
        std::fprintf(f, "v_apres_zero %d", j);
        write_vec(f, "", qa);
    }
    std::fclose(f);

    std::printf("[build_commun] %ld profils, %d Z -> %s\n", (long)N, (int)zs.size(), cp.output_file.c_str());
    std::printf("[build_commun] sigma (variance relative) : f(incl) de %+.3f a %+.3f, g(psi) de %+.3f a %+.3f\n",
                *std::min_element(sf.begin(), sf.end()), *std::max_element(sf.begin(), sf.end()),
                *std::min_element(sg.begin(), sg.end()), *std::max_element(sg.begin(), sg.end()));
    std::printf("[build_commun] rho1 : f(incl) de %+.3f a %+.3f, g(psi) de %+.3f a %+.3f\n",
                *std::min_element(rf_k[0].begin(), rf_k[0].end()), *std::max_element(rf_k[0].begin(), rf_k[0].end()),
                *std::min_element(rg_k[0].begin(), rg_k[0].end()), *std::max_element(rg_k[0].begin(), rg_k[0].end()));
    std::printf("[build_commun] fin (mm) : f(incl) de %+.3f a %+.3f, g(psi) de %+.3f a %+.3f\n",
                *std::min_element(ff.begin(), ff.end()), *std::max_element(ff.begin(), ff.end()),
                *std::min_element(fg.begin(), fg.end()), *std::max_element(fg.begin(), fg.end()));
    for (int j = 0; j < cp.n_motif; ++j)
        std::printf("[build_commun] motifs, incl %.1f a %.1f deg : %ld profils, %d motifs distincts\n", e_m[j], e_m[j + 1],
                    nb_m[j], (int)cnt_m[j].size());
}
