// etude_select.cpp : voir etude_frag.hpp
#include "etude_frag.hpp"

#include <cmath>
#include <random>

void etude_angles(const double u[3], double delta, double pitch_cm, double& incl, double& psi, double& p)
{
    const double rad = 57.29577951308232;
    const double uxy = std::sqrt(u[0] * u[0] + u[1] * u[1]);
    const double nu = std::sqrt(uxy * uxy + u[2] * u[2]);
    if (!(nu > 0.0)) {
        incl = 0.0;
        psi = 0.0;
        p = delta / pitch_cm;
        return;
    }
    incl = rad * std::atan2(std::fabs(u[2]), uxy);
    psi = rad * std::atan2(std::fabs(u[0]), std::fabs(u[1]));
    p = delta * (uxy / nu) / pitch_cm;
}

bool etude_ancrage(const std::vector<double>& q, int n, int A, double delta, double Q_ref, double& xa)
{
    if (n < 2 || A <= 0) return false;
    // repere depuis la fin : point 0 = fin du profil (q = 0), point j = noeud n - j, en x = j delta / A
    std::vector<double> xs(n + 1, 0.0), qs(n + 1, 0.0), I(n + 1, 0.0);
    for (int j = 1; j <= n; ++j) {
        xs[j] = j * delta / A;
        qs[j] = q[n - j];
    }
    for (int j = 1; j <= n; ++j) I[j] = I[j - 1] + 0.5 * (qs[j] + qs[j - 1]) * (xs[j] - xs[j - 1]);
    if (I[n] < Q_ref) return false;
    int j = 1;
    while (j < n && I[j] < Q_ref) ++j;                 // Q_ref dans [I[j-1], I[j]]
    // q lineaire entre deux points : R = qa t + a2 t^2 (t depuis xs[j-1]), resolution exacte
    const double h = xs[j] - xs[j - 1];
    const double qa = qs[j - 1], qb = qs[j];
    const double R = Q_ref - I[j - 1];
    const double a2 = (h > 0.0) ? 0.5 * (qb - qa) / h : 0.0;
    const double disc = qa * qa + 4.0 * a2 * R;
    const double den = qa + std::sqrt(disc > 0.0 ? disc : 0.0);
    double t = (den > 0.0) ? 2.0 * R / den : 0.0;
    if (t < 0.0) t = 0.0;
    if (t > h) t = h;
    xa = xs[j - 1] + t;
    return true;
}

void etude_select(const RecoFile& rf, const EtudeParams& par, std::vector<EtudeFrag>& out, EtudeSelCount& c)
{
    const double delta = rf.delta();
    const double Q_ref = par.eps_ref * 1.0e6 / par.W_eV;          // e-/u
    const double deg = 0.017453292519943295;
    const double cy_min = std::cos(par.theta_cible_max * deg);    // |u_y| minimum (coupure si theta_cible_max < 90)
    const long long n_ev = (par.n_events > 0 && par.n_events < rf.n_events()) ? par.n_events : rf.n_events();
    // un tirage par evenement, dans l'ordre du fichier, meme pour les evenements ecartes par la parite :
    // le choix du fragment d'un evenement ne depend ni de n_events ni de la parite
    std::mt19937 rng((unsigned)(par.seed + 31337));
    RecoEvent ev;
    out.clear();
    for (long long i = 0; i < n_ev; ++i) {
        const int u = (int)(rng() & 1u);
        if (par.parite == 1 && (i % 2) != 0) continue;
        if (par.parite == 2 && (i % 2) == 0) continue;
        if (par.reserve != 0) {
            const bool res = (i % par.reserve_modulo) == par.reserve_reste;
            if (par.reserve == 1 && res) { ++c.n_reserve; continue; }
            if (par.reserve == 2 && !res) { ++c.n_reserve; continue; }
        }
        rf.get_event(i, ev);
        ++c.n_ev;
        const int k0 = par.one_fragment ? u : 0;
        const int k1 = par.one_fragment ? u : 1;
        for (int k = k0; k <= k1; ++k) {
            const FragProfile& p = ev.frag[k];
            ++c.n_vus;
            if (p.Z < 0 || p.A <= 0) continue;
            ++c.n_etiq;
            if (par.require_contained && p.not_contained) { ++c.n_notc; continue; }
            if (par.exclure_rallonges && p.dL > 0.0) { ++c.n_ral; continue; }
            {
                const double nu = std::sqrt(p.u[0] * p.u[0] + p.u[1] * p.u[1] + p.u[2] * p.u[2]);
                if (par.theta_cible_max < 90.0 && !(nu > 0.0 && std::fabs(p.u[1]) / nu >= cy_min)) { ++c.n_theta; continue; }
                double inc, ps, pp;
                etude_angles(p.u, delta, par.pad_pitch_cm, inc, ps, pp);
                if (par.incl_max < 90.0 && inc > par.incl_max) { ++c.n_incl; continue; }
            }
            if (p.n < 2) { ++c.n_court; continue; }
            double xa = 0.0;
            if (!etude_ancrage(p.val, p.n, p.A, delta, Q_ref, xa)) { ++c.n_ancrage; continue; }
            EtudeFrag f;
            f.ev = (long)i;
            f.k = k;
            f.Z = p.Z;
            f.A = p.A;
            f.n = p.n;
            etude_angles(p.u, delta, par.pad_pitch_cm, f.incl, f.psi, f.p);
            f.Q = rf.profile_integral(p);
            f.keA = par.W_eV * 1.0e-6 * f.Q / p.A;
            f.xa = xa;
            f.s = 0.0;
            f.cnorm = 1.0;
            f.L_base = p.L_base;
            f.dL = p.dL;
            f.tail_ratio = p.tail_ratio;
            f.tail_sigma = p.tail_sigma;
            f.n_grid = p.n_grid;
            f.n_cut = p.n_cut;
            f.n_pos_cut = p.n_pos_cut;
            f.end10 = p.end_pos10;
            f.end25 = p.end_pos25;
            f.q = p.val;
            f.x.resize(p.n);
            for (int m = 0; m < p.n; ++m) f.x[m] = (p.n - m) * delta / p.A - xa;
            out.push_back(f);
            ++c.n_garde;
        }
    }
}
