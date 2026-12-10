// etude_etape2.cpp : voir etude_etape2.hpp
#include "etude_etape2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

bool fini(double v) { return v == v; }

// accumulateur de correlation de Pearson (sommes additives : des cellules peuvent etre regroupees)
struct Pa {
    double sa, sb, sab, saa, sbb;
    long n;
    Pa() : sa(0), sb(0), sab(0), saa(0), sbb(0), n(0) {}
    void add(double a, double b) { sa += a; sb += b; sab += a * b; saa += a * a; sbb += b * b; ++n; }
    void add(const Pa& o) { sa += o.sa; sb += o.sb; sab += o.sab; saa += o.saa; sbb += o.sbb; n += o.n; }
    double rho() const
    {
        if (n < 2) return NaN;
        const double c = sab / n - (sa / n) * (sb / n);
        const double va = saa / n - (sa / n) * (sa / n);
        const double vb = sbb / n - (sb / n) * (sb / n);
        return (va > 0.0 && vb > 0.0) ? c / std::sqrt(va * vb) : NaN;
    }
};

// somme (moyenne, ecart-type) : residu brut et mu
struct Sm {
    double sr, sr2, smu;
    long n;
    Sm() : sr(0), sr2(0), smu(0), n(0) {}
};

double centile_trie(const std::vector<double>& v, double p)
{
    if (v.empty()) return NaN;
    const double x = p * (double)(v.size() - 1);
    const size_t i = (size_t)x;
    if (i + 1 >= v.size()) return v.back();
    const double f = x - (double)i;
    return v[i] * (1.0 - f) + v[i + 1] * f;
}

FILE* ouvrir(const std::string& dir, const std::string& nom)
{
    const std::string path = dir + "/" + nom;
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    return f;
}

void entete(FILE* f, const char* titre, const EtudeParams& par, double delta)
{
    std::fprintf(f, "# etude_residu etape 2 : %s\n", titre);
    std::fprintf(f, "# eps_ref = %g\n# delta = %.6g\n# interieur_fin = %d\n# interieur_vertex = %d\n# n_min_pt = %d\n",
                 par.eps_ref, delta, par.interieur_fin, par.interieur_vertex, par.n_min_pt);
}

} // namespace

void etude_etape2(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta,
                  const EtudeParams& par, const std::string& dir)
{
    // --- Z analyses
    std::vector<int> Zl;
    for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it) Zl.push_back(it->first);
    if (Zl.empty()) throw std::runtime_error("etape 2 : aucun Z analyse");
    const size_t NZ = Zl.size();
    std::map<int, size_t> iz_of;
    for (size_t i = 0; i < NZ; ++i) iz_of[Zl[i]] = i;

    // --- tranches d'inclinaison (bornes du .cfg, sinon quantiles sur les fragments analyses) et de psi (egales) ;
    //     une inclinaison hors des bornes va dans la premiere ou la derniere tranche
    std::vector<double> ei;
    if (!par.incl_bornes.empty()) {
        ei = par.incl_bornes;
    } else {
        std::vector<double> inc;
        for (size_t i = 0; i < F.size(); ++i)
            if (!F[i].e.empty()) inc.push_back(F[i].incl);
        std::sort(inc.begin(), inc.end());
        ei.resize(par.n_incl + 1);
        for (int j = 0; j <= par.n_incl; ++j) ei[j] = centile_trie(inc, (double)j / par.n_incl);
    }
    const int NI = (int)ei.size() - 1, NP = par.n_psi;
    const int LAG = par.max_lag, NL = LAG + 1, NB = par.n_bord;
    int nmax = 0;
    for (size_t i = 0; i < F.size(); ++i) nmax = std::max(nmax, F[i].n);
    const int NN = nmax + 1;

    // --- accumulateurs (cellules les plus fines, regroupees a l'ecriture)
    std::vector<Pa> A(NZ * NI * NP * 2 * NL);        // interieur : Z, incl, psi, parite, lag
    std::vector<Pa> C(NZ * NI * NB * NL);            // fin : Z, incl, k_fin, lag
    std::vector<Pa> D(NZ * NI * NB * NL);            // vertex : Z, incl, k_vtx, lag
    std::vector<Pa> E(NZ * NN * NL);                 // longueur : Z, n, lag (interieur)
    std::vector<std::vector<std::vector<Sm> > > S(NZ);   // sigma : Z, incl, case de x
    for (size_t i = 0; i < NZ; ++i)
        S[i].assign(NI, std::vector<Sm>(M.find(Zl[i])->second.xg.size()));
    std::vector<long> ni(NI, 0);
    std::vector<double> pi(NI, 0.0);
    // longueur atypique : dn = n - mediane de n du Z, borne a +- DN
    const int DN = 6, NDN = 2 * DN + 1;
    std::vector<double> n_med(NZ, 0.0);
    {
        std::vector<std::vector<double> > vn(NZ);
        for (size_t i = 0; i < F.size(); ++i)
            if (!F[i].e.empty()) vn[iz_of[F[i].Z]].push_back(F[i].n);
        for (size_t iz = 0; iz < NZ; ++iz) {
            std::sort(vn[iz].begin(), vn[iz].end());
            n_med[iz] = centile_trie(vn[iz], 0.5);
        }
    }
    std::vector<Pa> Edn(NDN * NL);                       // rho interieur par dn (tous Z)
    // par Z (indice NZ : tous) et dn : effectif, sommes de incl, dL, tail_ratio, tail_sigma, L_base ; effectifs
    // par tranche d'inclinaison
    std::vector<double> at_s((NZ + 1) * NDN * 6, 0.0);
    std::vector<long> at_ni((NZ + 1) * NDN * NI, 0);
    // sigma du corps : Z, incl : somme des carres du residu centre (noeuds interieurs), somme de mu, effectif
    std::vector<double> sc2(NZ * NI, 0.0), scmu(NZ * NI, 0.0);
    std::vector<long> scn(NZ * NI, 0);

    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.e.empty()) continue;
        const size_t iz = iz_of[f.Z];
        int ii = 0;
        while (ii < NI - 1 && f.incl >= ei[ii + 1]) ++ii;
        int idn = (int)std::floor(f.n - n_med[iz] + 0.5);
        if (idn < -DN) idn = -DN;
        if (idn > DN) idn = DN;
        idn += DN;
        for (int w = 0; w < 2; ++w) {
            const size_t zz = (w == 0) ? iz : NZ;
            double* a = &at_s[(zz * NDN + idn) * 6];
            a[0] += 1.0; a[1] += f.incl; a[2] += f.dL; a[3] += f.tail_ratio; a[4] += f.tail_sigma; a[5] += f.L_base;
            ++at_ni[(zz * NDN + idn) * NI + ii];
        }
        int ip = (int)(f.psi / 90.0 * NP);
        if (ip < 0) ip = 0;
        if (ip > NP - 1) ip = NP - 1;
        const int pa = (int)(f.ev % 2);
        ++ni[ii];
        pi[ii] += f.p;
        const int n = f.n;
        for (int m = 0; m < n; ++m) {
            if (f.b[m] >= 0 && fini(f.r[m]) && fini(f.mun[m])) {
                Sm& s = S[iz][ii][f.b[m]];
                s.sr += f.r[m];
                s.sr2 += f.r[m] * f.r[m];
                s.smu += f.mun[m];
                ++s.n;
            }
            const int kf = n - 1 - m;
            if (kf >= par.interieur_fin && m >= par.interieur_vertex && f.b[m] >= 0 && fini(f.r[m]) && fini(f.mun[m])) {
                const double mr = M.find(f.Z)->second.mres[f.b[m]];
                if (fini(mr)) {
                    sc2[iz * NI + ii] += (f.r[m] - mr) * (f.r[m] - mr);
                    scmu[iz * NI + ii] += f.mun[m];
                    ++scn[iz * NI + ii];
                }
            }
            if (!fini(f.e[m])) continue;
            for (int L = 1; L <= LAG && L <= m; ++L) {
                const int j = m - L;
                if (!fini(f.e[j])) continue;
                const int kv = j;
                const double a = f.e[m], bb = f.e[j];
                if (kf >= par.interieur_fin && kv >= par.interieur_vertex) {
                    A[((((iz * NI + ii) * NP + ip) * 2 + pa) * NL) + L].add(a, bb);
                    E[(iz * NN + n) * NL + L].add(a, bb);
                    Edn[idn * NL + L].add(a, bb);
                }
                if (kf < NB) C[((iz * NI + ii) * NB + kf) * NL + L].add(a, bb);
                if (kv < NB) D[((iz * NI + ii) * NB + kv) * NL + L].add(a, bb);
            }
        }
    }

    // --- tranches.txt
    FILE* f = ouvrir(dir, "tranches.txt");
    entete(f, "tranches d'inclinaison (quantiles) et de psi", par, delta);
    std::fprintf(f, "# p = delta cos(incl) / pas des pads (pas = %g cm) ; psi en tranches egales de 0 a 90 degres (n_psi = %d)\n",
                 par.pad_pitch_cm, NP);
    std::fprintf(f, "# colonnes : tranche  incl_bas  incl_haut  N  p_moy\n");
    for (int j = 0; j < NI; ++j)
        std::fprintf(f, "%d %.3f %.3f %8ld %.5f\n", j, ei[j], ei[j + 1], ni[j], ni[j] ? pi[j] / ni[j] : NaN);
    std::fclose(f);

    // --- rho_interieur.txt : (Z ou tous) x (tranche ou toutes)
    f = ouvrir(dir, "rho_interieur.txt");
    entete(f, "rho(lag) du residu reduit, paires interieures", par, delta);
    std::fprintf(f, "# Z = 0 : tous les Z ; tranche = -1 : toutes les inclinaisons ; pair / impair : moities par indice d'evenement\n");
    std::fprintf(f, "# colonnes : Z  tranche  lag  n  rho  rho_pair  rho_impair\n");
    for (int zsel = -1; zsel < (int)NZ; ++zsel)
        for (int isel = -1; isel < NI; ++isel)
            for (int L = 1; L <= LAG; ++L) {
                Pa t, h[2];
                for (size_t iz = 0; iz < NZ; ++iz) {
                    if (zsel >= 0 && (int)iz != zsel) continue;
                    for (int ii = 0; ii < NI; ++ii) {
                        if (isel >= 0 && ii != isel) continue;
                        for (int ip = 0; ip < NP; ++ip)
                            for (int pa = 0; pa < 2; ++pa) {
                                const Pa& c = A[((((iz * NI + ii) * NP + ip) * 2 + pa) * NL) + L];
                                t.add(c);
                                h[pa].add(c);
                            }
                    }
                }
                if (t.n < par.n_min_pt) continue;
                std::fprintf(f, "%3d %2d %3d %9ld %.5f %.5f %.5f\n", zsel < 0 ? 0 : Zl[zsel], isel, L, t.n, t.rho(),
                             h[0].rho(), h[1].rho());
            }
    std::fclose(f);

    // --- rho_psi.txt : tous Z, (tranche ou toutes) x psi
    f = ouvrir(dir, "rho_psi.txt");
    entete(f, "rho(lag) du residu reduit, paires interieures, tous Z, par inclinaison et psi", par, delta);
    std::fprintf(f, "# colonnes : tranche  tranche_psi  psi_bas  psi_haut  lag  n  rho\n");
    for (int isel = -1; isel < NI; ++isel)
        for (int ip = 0; ip < NP; ++ip)
            for (int L = 1; L <= LAG; ++L) {
                Pa t;
                for (size_t iz = 0; iz < NZ; ++iz)
                    for (int ii = 0; ii < NI; ++ii) {
                        if (isel >= 0 && ii != isel) continue;
                        for (int pa = 0; pa < 2; ++pa) t.add(A[((((iz * NI + ii) * NP + ip) * 2 + pa) * NL) + L]);
                    }
                if (t.n < par.n_min_pt) continue;
                std::fprintf(f, "%2d %d %.2f %.2f %3d %9ld %.5f\n", isel, ip, 90.0 * ip / NP, 90.0 * (ip + 1) / NP, L, t.n,
                             t.rho());
            }
    std::fclose(f);

    // --- rho_fin.txt et rho_vertex.txt : par Z (toutes tranches) et, tous Z, par tranche (et toutes)
    for (int qui = 0; qui < 2; ++qui) {
        const std::vector<Pa>& T = (qui == 0) ? C : D;
        f = ouvrir(dir, qui == 0 ? "rho_fin.txt" : "rho_vertex.txt");
        entete(f, qui == 0 ? "rho(k_fin, lag) du residu reduit, k_fin = position du noeud cote fin comptee depuis la fin"
                           : "rho(k_vtx, lag) du residu reduit, k_vtx = position du noeud cote vertex comptee depuis le vertex",
               par, delta);
        std::fprintf(f, "# Z = 0 : tous les Z ; tranche = -1 : toutes les inclinaisons\n");
        std::fprintf(f, "# colonnes : Z  tranche  k  lag  n  rho\n");
        for (int zsel = -1; zsel < (int)NZ; ++zsel)
            for (int isel = -1; isel < NI; ++isel) {
                if (zsel >= 0 && isel >= 0) continue;           // par Z : toutes tranches seulement
                for (int k = 0; k < NB; ++k)
                    for (int L = 1; L <= LAG; ++L) {
                        Pa t;
                        for (size_t iz = 0; iz < NZ; ++iz) {
                            if (zsel >= 0 && (int)iz != zsel) continue;
                            for (int ii = 0; ii < NI; ++ii) {
                                if (isel >= 0 && ii != isel) continue;
                                t.add(T[((iz * NI + ii) * NB + k) * NL + L]);
                            }
                        }
                        if (t.n < par.n_min_pt) continue;
                        std::fprintf(f, "%3d %2d %3d %3d %9ld %.5f\n", zsel < 0 ? 0 : Zl[zsel], isel, k, L, t.n, t.rho());
                    }
            }
        std::fclose(f);
    }

    // --- rho_longueur.txt
    f = ouvrir(dir, "rho_longueur.txt");
    entete(f, "rho(lag) du residu reduit, paires interieures, par Z et nombre de noeuds (toutes inclinaisons)", par, delta);
    std::fprintf(f, "# colonnes : Z  n_noeuds  lag  n  rho\n");
    for (size_t iz = 0; iz < NZ; ++iz)
        for (int nn = 0; nn < NN; ++nn)
            for (int L = 1; L <= LAG; ++L) {
                const Pa& t = E[(iz * NN + nn) * NL + L];
                if (t.n < par.n_min_pt) continue;
                std::fprintf(f, "%3d %3d %3d %9ld %.5f\n", Zl[iz], nn, L, t.n, t.rho());
            }
    std::fclose(f);

    // --- sigma_mu.txt
    f = ouvrir(dir, "sigma_mu.txt");
    entete(f, "ecart-type du residu brut (e-/cm) et mu (e-/cm) par Z, tranche d'inclinaison (-1 : toutes) et case de x", par,
           delta);
    std::fprintf(f, "# colonnes : Z  tranche  x  n  mu  sigma\n");
    for (size_t iz = 0; iz < NZ; ++iz) {
        const ZMoyenne& Mz = M.find(Zl[iz])->second;
        for (int isel = -1; isel < NI; ++isel)
            for (size_t g = 0; g < Mz.xg.size(); ++g) {
                Sm t;
                for (int ii = 0; ii < NI; ++ii) {
                    if (isel >= 0 && ii != isel) continue;
                    const Sm& s = S[iz][ii][g];
                    t.sr += s.sr;
                    t.sr2 += s.sr2;
                    t.smu += s.smu;
                    t.n += s.n;
                }
                if (t.n < par.n_min_pt) continue;
                const double m = t.sr / t.n;
                const double v = (t.sr2 - t.n * m * m) / (t.n - 1);
                std::fprintf(f, "%3d %2d %.7e %8ld %.7e %.7e\n", Zl[iz], isel, Mz.xg[g], t.n, t.smu / t.n,
                             v > 0.0 ? std::sqrt(v) : 0.0);
            }
    }
    std::fclose(f);

    // --- sigma_corps.txt
    f = ouvrir(dir, "sigma_corps.txt");
    entete(f, "ecart-type du residu (centre par case) sur les noeuds interieurs, par Z et tranche d'inclinaison", par,
           delta);
    std::fprintf(f, "# tranche = -1 : toutes les inclinaisons\n");
    std::fprintf(f, "# colonnes : Z  tranche  n_noeuds  sigma (e-/cm)  mu_moy (e-/cm)  sigma/Z  sigma/mu_moy\n");
    for (size_t iz = 0; iz < NZ; ++iz)
        for (int isel = -1; isel < NI; ++isel) {
            double s2 = 0.0, smu = 0.0;
            long nn = 0;
            for (int ii = 0; ii < NI; ++ii) {
                if (isel >= 0 && ii != isel) continue;
                s2 += sc2[iz * NI + ii];
                smu += scmu[iz * NI + ii];
                nn += scn[iz * NI + ii];
            }
            if (nn < par.n_min_pt) continue;
            const double sg = std::sqrt(s2 / nn), mm = smu / nn;
            std::fprintf(f, "%3d %2d %9ld %.6e %.6e %.5g %.5g\n", Zl[iz], isel, nn, sg, mm, sg / Zl[iz], sg / mm);
        }
    std::fclose(f);

    // --- longueur_atypique.txt et rho_dn.txt
    f = ouvrir(dir, "longueur_atypique.txt");
    entete(f, "profils selon dn = n - mediane de n du Z (borne a +- 6)", par, delta);
    std::fprintf(f, "# Z = 0 : tous les Z ; moyennes de incl (degres), dL, L_base (cm), tail_ratio, tail_sigma ;\n");
    std::fprintf(f, "#   puis effectifs par tranche d'inclinaison (bornes dans tranches.txt)\n");
    std::fprintf(f, "# colonnes : Z  dn  N  incl_moy  dL_moy  tail_ratio_moy  tail_sigma_moy  L_base_moy  N_tranche_0 ..\n");
    for (size_t zz = 0; zz <= NZ; ++zz)
        for (int k = 0; k < NDN; ++k) {
            const double* a = &at_s[(zz * NDN + k) * 6];
            if (a[0] < 1.0) continue;
            std::fprintf(f, "%3d %3d %8.0f %.4f %.5g %.5g %.5g %.5g", zz == NZ ? 0 : Zl[zz], k - DN, a[0], a[1] / a[0],
                         a[2] / a[0], a[3] / a[0], a[4] / a[0], a[5] / a[0]);
            for (int ii = 0; ii < NI; ++ii) std::fprintf(f, " %ld", at_ni[(zz * NDN + k) * NI + ii]);
            std::fprintf(f, "\n");
        }
    std::fclose(f);
    f = ouvrir(dir, "rho_dn.txt");
    entete(f, "rho(lag) du residu reduit, paires interieures, tous Z, selon dn = n - mediane de n du Z", par, delta);
    std::fprintf(f, "# colonnes : dn  lag  n  rho\n");
    for (int k = 0; k < NDN; ++k)
        for (int L = 1; L <= LAG; ++L) {
            const Pa& t = Edn[k * NL + L];
            if (t.n < par.n_min_pt) continue;
            std::fprintf(f, "%3d %3d %9ld %.5f\n", k - DN, L, t.n, t.rho());
        }
    std::fclose(f);

    std::printf("[etape2] %ld Z, %d tranches d'inclinaison, %d de psi ; fichiers dans %s\n", (long)NZ, NI, NP, dir.c_str());
}
