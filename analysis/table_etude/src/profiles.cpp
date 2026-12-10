// profiles.cpp : voir profiles.hpp
#include "profiles.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>

// integrale cumulee de q sur x (trapezes, exacte pour un profil lineaire par morceaux), I[0] = 0
void cumulative(const std::vector<double>& x, const std::vector<double>& q, std::vector<double>& I)
{
    I.assign(x.size(), 0.0);
    for (size_t j = 1; j < x.size(); ++j)
        I[j] = I[j - 1] + 0.5 * (q[j] + q[j - 1]) * (x[j] - x[j - 1]);
}

// abscisse xa ou l'integrale cumulee atteint Q. Entre deux points, q est lineaire et l'integrale est du second
// degre en x : resolution exacte. Renvoie false si l'integrale totale est inferieure a Q.
bool anchor_position(const std::vector<double>& x, const std::vector<double>& q,
                     const std::vector<double>& I, double Q, double& xa)
{
    const size_t n = x.size();
    if (n < 2 || I[n - 1] < Q) return false;
    size_t j = 1;
    while (j < n - 1 && I[j] < Q) ++j;          // Q dans [I[j-1], I[j]]
    const double h  = x[j] - x[j - 1];
    const double qa = q[j - 1], qb = q[j];
    const double R  = Q - I[j - 1];             // reste a integrer a partir de x[j-1]
    // R = qa t + a2 t^2, a2 = (qb - qa) / (2 h), t dans [0, h] ; racine stable : t = 2 R / (qa + racine(qa^2 + 4 a2 R))
    const double a2 = (h > 0.0) ? 0.5 * (qb - qa) / h : 0.0;
    const double disc = qa * qa + 4.0 * a2 * R;
    const double den = qa + std::sqrt(disc > 0.0 ? disc : 0.0);
    double t = (den > 0.0) ? 2.0 * R / den : 0.0;
    if (t < 0.0) t = 0.0;
    if (t > h) t = h;
    xa = x[j - 1] + t;
    return true;
}

// interpolation lineaire sur les n premiers points (x croissant) ; hors bornes : valeur du bord
double interp_at(const std::vector<double>& x, const std::vector<double>& y, size_t n, double xv)
{
    if (n == 0) return 0.0;
    if (xv <= x[0]) return y[0];
    if (xv >= x[n - 1]) return y[n - 1];
    // recherche par dichotomie du premier j >= 1 tel que x[j] >= xv (meme resultat que la recherche lineaire)
    size_t lo = 1, hi = n - 1;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (x[mid] < xv) lo = mid + 1;
        else hi = mid;
    }
    const size_t j = lo;
    const double f = (xv - x[j - 1]) / (x[j] - x[j - 1]);
    return y[j - 1] + f * (y[j] - y[j - 1]);
}

// cree le dossier s'il n'existe pas
void make_dir(const std::string& d)
{
    struct stat st;
    if (stat(d.c_str(), &st) == 0) {
        if (!S_ISDIR(st.st_mode)) throw std::runtime_error("output_dir existe mais n'est pas un dossier : " + d);
        return;
    }
    if (mkdir(d.c_str(), 0755) != 0)
        throw std::runtime_error("impossible de creer output_dir " + d + " : " + std::strerror(errno));
}

int make_prof(int A, const double* val, int n, double delta, double W_eV, double Q_ref, int n_skip, Prof& pr)
{
    const int nkeep = n - n_skip;
    if (nkeep < 2) return 1;
    double integ = 0.0;                     // integrale du profil (e-) : delta/2 au noeud 0, delta ensuite
    for (int m = 0; m < n; ++m) integ += (m == 0 ? 0.5 * delta : delta) * val[m];
    pr.A = A;
    pr.u[0] = pr.u[1] = pr.u[2] = 0.0;
    pr.n_nodes = n;
    pr.keA = W_eV * 1.0e-6 * integ / A;
    pr.x.resize(nkeep + 1);
    pr.q.resize(nkeep + 1);
    pr.x[0] = 0.0;                          // fin du profil : s = n delta, q = 0
    pr.q[0] = 0.0;
    for (int j = 1; j <= nkeep; ++j) {      // noeud m = n - j, a r = j delta de la fin
        pr.x[j] = j * delta / A;
        pr.q[j] = val[n - j];
    }
    std::vector<double> I;
    cumulative(pr.x, pr.q, I);
    double xa = 0.0;
    if (!anchor_position(pr.x, pr.q, I, Q_ref, xa)) return 2;
    for (size_t j = 0; j < pr.x.size(); ++j) pr.x[j] -= xa;
    return 0;
}

long long events_to_process(const RecoFile& rf, long long n_events)
{
    return (n_events > 0 && n_events < rf.n_events()) ? n_events : rf.n_events();
}

void pick_fragment(const RecoEvent& ev, int one_fragment, int u, int& k_first, int& k_last, int& is_heavy)
{
    is_heavy = -1;
    if (!one_fragment) { k_first = 0; k_last = 1; return; }
    const int A0 = ev.frag[0].A, A1 = ev.frag[1].A;
    int k = u;                                   // A inconnus ou egaux : fragment 0 ou 1 au hasard
    if (A0 > 0 && A1 > 0 && A0 != A1) {
        const int kH = (A0 > A1) ? 0 : 1;
        k = (u == 1) ? kH : 1 - kH;              // u = 1 : lourd ; u = 0 : leger
        is_heavy = u;
    }
    k_first = k;
    k_last = k;
}

void collect_profiles(const RecoFile& rf, const BuildTableParams& par, const std::vector<int>& only_Z,
                      std::map<int, std::vector<Prof> >& byZ, std::map<int, ZCount>& cnt, SelectionStats& st)
{
    const double delta = rf.delta();
    const double Q_ref = par.eps_ref * 1.0e6 / par.W_eV;      // e-/u
    const long long n_ev = events_to_process(rf, par.n_events);
    // un tirage par evenement, dans l'ordre du fichier : le choix d'un evenement ne depend pas de n_events
    std::mt19937 rng((unsigned)(par.seed + 31337));
    RecoEvent ev;
    for (long long i = 0; i < n_ev; ++i) {
        rf.get_event(i, ev);
        ++st.n_ev;
        const int u = (int)(rng() & 1u);
        int k_first, k_last, is_heavy;
        pick_fragment(ev, par.one_fragment, u, k_first, k_last, is_heavy);
        if (is_heavy == 1) ++st.n_H;
        if (is_heavy == 0) ++st.n_L;
        for (int k = k_first; k <= k_last; ++k) {
            const FragProfile& p = ev.frag[k];
            ++st.n_frag;
            if (p.Z < 0 || p.A <= 0) continue;
            ++st.n_lab;
            if (par.Z_min > 0 && p.Z < par.Z_min) continue;
            if (par.Z_max > 0 && p.Z > par.Z_max) continue;
            if (!only_Z.empty() && std::find(only_Z.begin(), only_Z.end(), p.Z) == only_Z.end()) continue;
            if (par.require_contained && p.not_contained) { ++st.n_notc; continue; }
            ZCount& c = cnt[p.Z];
            ++c.n_sel;
            if (par.dkg > 0.0) {
                const double z_end = ev.vertex[2] + p.n * delta * p.u[2];   // fin du dernier chapeau
                if (z_end >= par.dkg) { ++c.n_grid; continue; }
            }
            Prof pr;
            pr.ev = (long)i;
            pr.frag = k;
            const int st_mk = make_prof(p.A, p.n > 0 ? &p.val[0] : 0, p.n, delta, par.W_eV, Q_ref, par.n_skip, pr);
            if (st_mk == 1) { ++c.n_short; continue; }
            if (st_mk == 2) { ++c.n_ecart; continue; }
            pr.u[0] = p.u[0]; pr.u[1] = p.u[1]; pr.u[2] = p.u[2];
            byZ[p.Z].push_back(pr);
        }
    }
}
