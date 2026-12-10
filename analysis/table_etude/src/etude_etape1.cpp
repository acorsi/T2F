// etude_etape1.cpp : voir etude_etape1.hpp
#include "etude_etape1.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

bool fini(double v) { return v == v; }

// centile p (0 a 1) d'un vecteur deja trie, interpolation lineaire
double centile_trie(const std::vector<double>& v, double p)
{
    if (v.empty()) return NaN;
    const double x = p * (double)(v.size() - 1);
    const size_t i = (size_t)x;
    if (i + 1 >= v.size()) return v.back();
    const double f = x - (double)i;
    return v[i] * (1.0 - f) + v[i + 1] * f;
}

// centiles 5, 50 et 95 %
void c3(std::vector<double> v, double out[3])
{
    std::sort(v.begin(), v.end());
    out[0] = centile_trie(v, 0.05);
    out[1] = centile_trie(v, 0.50);
    out[2] = centile_trie(v, 0.95);
}

FILE* ouvrir(const std::string& dir, const std::string& nom)
{
    const std::string path = dir + "/" + nom;
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    return f;
}

// ---------------------------------------------------------------------------
// analyse d'un Z : ecriture du profil moyen et du residu, correlations par paires
// ---------------------------------------------------------------------------
void analyse_Z(int Z, const std::vector<size_t>& idx, const std::vector<EtudeFrag>& F, const ZMoyenne& Mz,
               double delta, const EtudeParams& par)
{
    const size_t N = idx.size();
    const int LAG = par.max_lag;
    const size_t G = Mz.xg.size();
    const std::vector<double>& xg = Mz.xg;
    const std::vector<double>& mu = Mz.mu;
    const std::vector<long>& nmu = Mz.nmu;
    const std::vector<long>& rn = Mz.rn;
    const std::vector<double>& mres = Mz.mres;
    const std::vector<double>& sres = Mz.sres;
    const double A_moy = Mz.A_moy, dx = Mz.dx, mu_max = Mz.mu_max;

    // --- correlations par paires (m, m - lag) : le noeud m est cote fin, le noeud m - lag est a lag noeuds vers
    //     le vertex ; la paire est rangee dans la case du noeud m ; residus centres par la moyenne de leur case
    const size_t NL = (size_t)LAG + 1;
    std::vector<double> sab(G * NL, 0.0), saa(G * NL, 0.0), sbb(G * NL, 0.0);
    std::vector<long> cnt(G * NL, 0);
    std::vector<double> z;
    for (size_t r = 0; r < N; ++r) {
        const EtudeFrag& fr = F[idx[r]];
        const size_t n = fr.r.size();
        z.assign(n, NaN);
        for (size_t m = 0; m < n; ++m) {
            const int b = fr.b[m];
            if (b >= 0 && fini(fr.r[m]) && fini(mres[b])) z[m] = fr.r[m] - mres[b];
        }
        for (size_t m = 0; m < n; ++m) {
            if (!fini(z[m])) continue;
            const size_t b = (size_t)fr.b[m];
            for (int L = 1; L <= LAG && (size_t)L <= m; ++L) {
                const double zb = z[m - L];
                if (!fini(zb)) continue;
                const size_t c = b * NL + (size_t)L;
                sab[c] += z[m] * zb;
                saa[c] += z[m] * z[m];
                sbb[c] += zb * zb;
                ++cnt[c];
            }
        }
    }

    // --- ecriture
    char nom[64];
    std::snprintf(nom, sizeof(nom), "Z%d_moyenne.txt", Z);
    FILE* f = ouvrir(par.output_dir, nom);
    std::fprintf(f, "# etude_residu etape 1 : Z = %d, profil moyen et residu aux noeuds\n", Z);
    std::fprintf(f, "# Z = %d\n# N = %ld\n# A_moy = %.4f\n# delta = %.6g\n# dx = %.7e\n# mu_max = %.7e\n", Z, (long)N, A_moy,
                 delta, dx, mu_max);
    std::fprintf(f, "# x : r/A (cm/u), 0 = ancrage (eps_ref = %g MeV/u), x > 0 vers le vertex ; pas dx = delta / A_moy\n",
                 par.eps_ref);
    std::fprintf(f, "# mu : profil moyen (e-/cm, profils interpoles aux points de grille, q = 0 apres la fin du profil)\n");
    std::fprintf(f, "# residu : q_m - mu(x_m) aux noeuds (sans interpolation du residu), noeuds ranges au point le plus proche\n");
    std::fprintf(f, "# colonnes : x  n_mu  mu  n_res  moy_res  sigma_res  sigma_res/mu\n");
    for (size_t g = 0; g < G; ++g) {
        if (nmu[g] == 0 && rn[g] == 0) continue;
        const double rel = (fini(mu[g]) && mu[g] > 0.0 && fini(sres[g])) ? sres[g] / mu[g] : NaN;
        std::fprintf(f, "%.7e %7ld %.7e %7ld %.7e %.7e %.5e\n", xg[g], nmu[g], mu[g], rn[g], mres[g], sres[g], rel);
    }
    std::fclose(f);

    std::snprintf(nom, sizeof(nom), "Z%d_rho.txt", Z);
    f = ouvrir(par.output_dir, nom);
    std::fprintf(f, "# etude_residu etape 1 : Z = %d, correlation du residu entre noeuds d'un meme profil\n", Z);
    std::fprintf(f, "# Z = %d\n# N = %ld\n# A_moy = %.4f\n# delta = %.6g\n# dx = %.7e\n# mu_max = %.7e\n", Z, (long)N, A_moy,
                 delta, dx, mu_max);
    std::fprintf(f, "# paire (m, m - lag) : x = position du noeud m (cote fin), le second noeud est a lag noeuds vers le vertex\n");
    std::fprintf(f, "# residus centres par la moyenne de leur case ; lignes avec n >= n_min_pt = %d\n", par.n_min_pt);
    std::fprintf(f, "# colonnes : x  lag  n  rho\n");
    for (size_t g = 0; g < G; ++g)
        for (int L = 1; L <= LAG; ++L) {
            const size_t c = g * NL + (size_t)L;
            if (cnt[c] < (long)par.n_min_pt) continue;
            const double rho = (saa[c] > 0.0 && sbb[c] > 0.0) ? sab[c] / std::sqrt(saa[c] * sbb[c]) : NaN;
            std::fprintf(f, "%.7e %3d %7ld %.5f\n", xg[g], L, cnt[c], rho);
        }
    std::fclose(f);

    std::printf("[etape1] Z = %2d : %6ld profils, A_moy %.2f, grille %ld points (dx = %.4g cm/u), mu_max %.4g e-/cm\n", Z,
                (long)N, A_moy, (long)G, dx, mu_max);
}

} // namespace

void etude_etape1(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par)
{
    std::printf("\n=== etape 1 : etat des lieux (%ld profils) ===\n", (long)F.size());
    if (F.empty()) throw std::runtime_error("etape 1 : aucun profil retenu");

    // --- 1. distribution globale du nombre de noeuds
    int nmax = 0;
    for (size_t i = 0; i < F.size(); ++i) nmax = std::max(nmax, F[i].n);
    std::vector<long> h(nmax + 1, 0);
    for (size_t i = 0; i < F.size(); ++i) ++h[F[i].n];
    FILE* f = ouvrir(par.output_dir, "longueurs_global.txt");
    std::fprintf(f, "# etude_residu etape 1 : nombre de noeuds par profil, tous Z (%ld profils)\n", (long)F.size());
    std::fprintf(f, "# delta = %.6g\n", delta);
    std::fprintf(f, "# colonnes : n_noeuds  nombre\n");
    for (int n = 0; n <= nmax; ++n)
        if (h[n] > 0) std::fprintf(f, "%d %ld\n", n, h[n]);
    std::fclose(f);

    // --- 2. par Z
    std::map<int, std::vector<size_t> > parZ;
    for (size_t i = 0; i < F.size(); ++i) parZ[F[i].Z].push_back(i);
    f = ouvrir(par.output_dir, "longueurs_Z.txt");
    std::fprintf(f, "# etude_residu etape 1 : par Z, centiles 5 / 50 / 95 %%\n");
    std::fprintf(f, "# n : noeuds par profil ; x_fin : fin du profil (cm/u, = -x_a) ; x_vtx : noeud du vertex (cm/u) ;\n");
    std::fprintf(f, "#   keA : energie apparente par nucleon (MeV/u) ; x = 0 a l'ancrage (eps_ref = %g MeV/u)\n", par.eps_ref);
    std::fprintf(f, "# colonnes : Z  N  A_moy  A_min  A_max  n_05 n_50 n_95  xfin_05 xfin_50 xfin_95  xvtx_05 xvtx_50 xvtx_95"
                    "  keA_05 keA_50 keA_95\n");
    for (std::map<int, std::vector<size_t> >::const_iterator it = parZ.begin(); it != parZ.end(); ++it) {
        const std::vector<size_t>& id = it->second;
        std::vector<double> vn, vf, vv, vk;
        double As = 0.0;
        int Amin = 100000, Amax = 0;
        for (size_t r = 0; r < id.size(); ++r) {
            const EtudeFrag& e = F[id[r]];
            vn.push_back(e.n);
            vf.push_back(-e.xa);
            vv.push_back(e.x[0]);
            vk.push_back(e.keA);
            As += e.A;
            Amin = std::min(Amin, e.A);
            Amax = std::max(Amax, e.A);
        }
        double cn[3], cf[3], cv[3], ck[3];
        c3(vn, cn);
        c3(vf, cf);
        c3(vv, cv);
        c3(vk, ck);
        std::fprintf(f, "%3d %7ld %8.3f %4d %4d  %5.1f %5.1f %5.1f  %.5e %.5e %.5e  %.5e %.5e %.5e  %.4f %.4f %.4f\n",
                     it->first, (long)id.size(), As / (double)id.size(), Amin, Amax, cn[0], cn[1], cn[2], cf[0], cf[1], cf[2],
                     cv[0], cv[1], cv[2], ck[0], ck[1], ck[2]);
    }
    std::fclose(f);

    // --- 3. par tranche d'inclinaison (bornes : quantiles de l'inclinaison de tous les profils)
    std::vector<double> inc(F.size());
    for (size_t i = 0; i < F.size(); ++i) inc[i] = F[i].incl;
    std::sort(inc.begin(), inc.end());
    const int NI = (par.n_incl > 0) ? par.n_incl : 1;
    std::vector<double> e(NI + 1);
    for (int j = 0; j <= NI; ++j) e[j] = centile_trie(inc, (double)j / NI);
    std::vector<std::vector<double> > vn_i(NI);
    std::vector<double> p_i(NI, 0.0), psi_i(NI, 0.0);
    for (size_t i = 0; i < F.size(); ++i) {
        int j = 0;
        while (j < NI - 1 && F[i].incl >= e[j + 1]) ++j;
        vn_i[j].push_back(F[i].n);
        p_i[j] += F[i].p;
        psi_i[j] += F[i].psi;
    }
    f = ouvrir(par.output_dir, "longueurs_incl.txt");
    std::fprintf(f, "# etude_residu etape 1 : par tranche d'inclinaison (quantiles), tous Z\n");
    std::fprintf(f, "# incl = atan(|uz| / racine(ux^2 + uy^2)) (degres) ; p = delta cos(incl) / pas des pads (pas = %g cm)\n",
                 par.pad_pitch_cm);
    std::fprintf(f, "# colonnes : tranche  incl_bas  incl_haut  N  p_moy  psi_moy  n_05 n_50 n_95\n");
    for (int j = 0; j < NI; ++j) {
        const size_t nb = vn_i[j].size();
        double cn[3] = {NaN, NaN, NaN};
        if (nb > 0) c3(vn_i[j], cn);
        std::fprintf(f, "%d %.3f %.3f %7ld %.5f %.3f  %5.1f %5.1f %5.1f\n", j, e[j], e[j + 1], (long)nb,
                     nb ? p_i[j] / nb : NaN, nb ? psi_i[j] / nb : NaN, cn[0], cn[1], cn[2]);
    }
    std::fclose(f);

    // --- 4. par Z : profil moyen, residus, correlations
    int n_an = 0;
    for (std::map<int, std::vector<size_t> >::const_iterator it = parZ.begin(); it != parZ.end(); ++it) {
        std::map<int, ZMoyenne>::const_iterator im = M.find(it->first);
        if (im == M.end()) {
            std::printf("[etape1] Z = %2d : %ld profils < n_min = %d, non analyse\n", it->first, (long)it->second.size(),
                        par.n_min);
            continue;
        }
        analyse_Z(it->first, it->second, F, im->second, delta, par);
        ++n_an;
    }
    std::printf("[etape1] %d Z analyses ; fichiers dans %s\n", n_an, par.output_dir.c_str());
}
