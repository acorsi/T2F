// ---------------------------------------------------------------------------
// etude_fin.cpp (build_tables) : etape "mesures" -- profils moyens, fins et couverture par Z
// (reprise sans changement de etude_fin9 de analysis/table_etude/src/etude_fin.cpp ; les autres etapes de l'etude
// n'existent pas ici)
// ---------------------------------------------------------------------------
#include "etude_fin.hpp"
#include "etude_residus.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>


static int tranche7(const std::vector<double>& ei, double incl)
{
    const int NI = (int)ei.size() - 1;
    if (NI < 1 || incl < ei[0] || incl > ei[NI]) return -1;
    int ii = 0;
    while (ii < NI - 1 && incl >= ei[ii + 1]) ++ii;
    return ii;
}

// quantile p d'un vecteur trie (interpolation lineaire)
static double quant7(const std::vector<double>& v, double p)
{
    if (v.empty()) return NAN;
    const double r = p * (v.size() - 1);
    const size_t i = (size_t)r;
    if (i + 1 >= v.size()) return v.back();
    return v[i] + (r - i) * (v[i + 1] - v[i]);
}

static double frac8(double v) { return v - std::floor(v); }

struct Stat8 {
    double n, s, s2;
    Stat8() : n(0), s(0), s2(0) {}
    void add(double v) { n += 1; s += v; s2 += v * v; }
    double moy() const { return n > 0 ? s / n : NAN; }
    double et() const { if (n < 2) return NAN; const double m = s / n; const double v = s2 / n - m * m; return v > 0 ? std::sqrt(v) : 0.0; }
};

// ===========================================================================
// etape 9 : couverture et donnees pour l'etude de l'extrapolation a grand KE/A -- voir etude_fin.hpp
// ===========================================================================

// energie apparente restante par nucleon (MeV/u) aux points de la grille grossiere : W x integrale du profil moyen
// depuis le debut de la grille fine (meme definition que l'ancrage total) ; NaN au-dela de la zone definie
// meme chose aux points de la grille fine
static std::vector<double> eps_fine(const ZMoyenne& Mz, double W_eV)
{
    const size_t GF = Mz.xf.size();
    std::vector<double> e(GF, NAN);
    if (GF == 0) return e;
    e[0] = 0.0;
    for (size_t g = 1; g < GF; ++g) {
        if (!(Mz.muf[g] == Mz.muf[g]) || !(Mz.muf[g - 1] == Mz.muf[g - 1])) break;
        e[g] = e[g - 1] + 0.5 * (Mz.muf[g] + Mz.muf[g - 1]) * Mz.dxf * W_eV * 1.0e-6;
    }
    return e;
}

static std::vector<double> eps_grille(const ZMoyenne& Mz, double W_eV)
{
    const size_t GF = Mz.xf.size(), G = Mz.xg.size();
    const size_t sp = (G > 1) ? (GF - 1) / (G - 1) : 1;
    const std::vector<double> ef = eps_fine(Mz, W_eV);
    std::vector<double> e(G, NAN);
    for (size_t g = 0; g < G; ++g) e[g] = ef[g * sp];
    return e;
}

void etude_fin9(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                const std::string& dir)
{
    // --- coupure en KE/A par Z (quantile extrap_frac) et sous-echantillon
    std::map<int, std::vector<double> > kz;
    std::map<int, std::vector<int> > nz;
    for (size_t i = 0; i < F.size(); ++i)
        if (!F[i].e.empty()) { kz[F[i].Z].push_back(F[i].keA); nz[F[i].Z].push_back(F[i].n); }
    std::map<int, double> cut;
    for (std::map<int, std::vector<double> >::iterator it = kz.begin(); it != kz.end(); ++it) {
        std::sort(it->second.begin(), it->second.end());
        cut[it->first] = quant7(it->second, par.extrap_frac);
    }
    std::vector<EtudeFrag> Fs;
    for (size_t i = 0; i < F.size(); ++i) {
        std::map<int, double>::const_iterator ic = cut.find(F[i].Z);
        if (ic != cut.end() && F[i].keA <= ic->second) Fs.push_back(F[i]);
    }
    std::printf("[extrap] profil moyen recalcule sur les profils de KE/A <= quantile %.2f de leur Z (%ld profils)\n",
                par.extrap_frac, (long)Fs.size());
    std::map<int, ZMoyenne> Ms;
    etude_residus(Fs, delta, par, "total", Ms);

    // --- fichiers
    const std::string pc = dir + "/couverture.txt";
    FILE* fc = std::fopen(pc.c_str(), "w");
    if (!fc) throw std::runtime_error("impossible d'ecrire " + pc);
    std::fprintf(fc, "# etape 9 : couverture par Z ; eps = energie apparente restante par nucleon (MeV/u) au point le plus "
                     "loin cote vertex ou le profil moyen est mesure (au moins n_min_pt profils)\n");
    std::fprintf(fc, "# colonnes : Z N A_moy keA_min keA_5%% keA_95%% keA_max keA_coupure n_min n_max x_max eps_max "
                     "eps_max_coupe\n");
    const std::string pm = dir + "/mu_eps.txt";
    FILE* fm = std::fopen(pm.c_str(), "w");
    if (!fm) throw std::runtime_error("impossible d'ecrire " + pm);
    std::fprintf(fm, "# etape 9 : profil moyen et cases par Z ; jeu 0 = tous les profils, jeu 1 = KE/A <= coupure\n");
    std::fprintf(fm, "# colonnes : Z jeu x(cm/u) eps(MeV/u) mu nmu mres sres rn\n");
    for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it) {
        const int Z = it->first;
        std::map<int, ZMoyenne>::const_iterator is = Ms.find(Z);
        const ZMoyenne* J[2] = {&it->second, is == Ms.end() ? 0 : &is->second};
        double emax[2] = {NAN, NAN}, xmax0 = NAN;
        for (int j = 0; j < 2; ++j) {
            if (!J[j]) continue;
            const ZMoyenne& Mz = *J[j];
            const std::vector<double> e = eps_grille(Mz, par.W_eV);
            for (size_t g = 0; g < Mz.xg.size(); ++g) {
                std::fprintf(fm, "%d %d %.6f %.5f %.6e %ld %.6e %.6e %ld\n", Z, j, Mz.xg[g], e[g], Mz.mu[g], Mz.nmu[g],
                             Mz.mres[g], Mz.sres[g], Mz.rn[g]);
                if (Mz.nmu[g] >= par.n_min_pt && e[g] == e[g]) {
                    emax[j] = e[g];
                    if (j == 0) xmax0 = Mz.xg[g];
                }
            }
        }
        std::vector<double>& k = kz[Z];
        std::vector<int>& nn = nz[Z];
        std::sort(nn.begin(), nn.end());
        std::fprintf(fc, "%d %ld %.2f %.4f %.4f %.4f %.4f %.4f %d %d %.6f %.4f %.4f\n", Z, (long)k.size(),
                     it->second.A_moy, k.front(), quant7(k, 0.05), quant7(k, 0.95), k.back(), cut[Z], nn.front(),
                     nn.back(), xmax0, emax[0], emax[1]);
    }
    std::fclose(fc);
    std::fclose(fm);

    // --- profil moyen sur la grille fine (jeu 0), pour l'extrapolation en Z de la fin de trace ;
    //     nmu = profils couvrant le point grossier le plus proche
    const std::string pff = dir + "/mu_fin.txt";
    {
        FILE* ff = std::fopen(pff.c_str(), "w");
        if (!ff) throw std::runtime_error("impossible d'ecrire " + pff);
        std::fprintf(ff, "# etape 9 : profil moyen sur la grille fine (tous les profils)\n");
        std::fprintf(ff, "# colonnes : Z x(cm/u) eps(MeV/u) mu nmu\n");
        for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it) {
            const ZMoyenne& Mz = it->second;
            const size_t GF = Mz.xf.size(), G = Mz.xg.size();
            if (G < 2) continue;
            const size_t sp = (GF - 1) / (G - 1);
            const std::vector<double> ef = eps_fine(Mz, par.W_eV);
            for (size_t g = 0; g < GF; ++g) {
                if (!(Mz.muf[g] == Mz.muf[g]) || !(ef[g] == ef[g])) continue;
                size_t gg = (g + sp / 2) / sp;
                if (gg >= G) gg = G - 1;
                std::fprintf(ff, "%d %.7f %.6e %.6e %ld\n", it->first, Mz.xf[g], ef[g], Mz.muf[g], Mz.nmu[gg]);
            }
        }
        std::fclose(ff);
    }

    // --- position de fin par Z : x_fin = x[n-1] - delta / A (repere de l'ancrage, cm/u) ; dend = 10 A (x_fin -
    //     mediane du Z) (mm) ; phase = partie fractionnaire de L / pas, L = 10 A (x[0] - mediane du Z) (vertex, mm) ;
    //     pente de dend en KE/A (moindres carres) ; par Z et case de phase (NPH cases) : quantiles de dend
    const std::string pfz = dir + "/fin_z.txt";
    const std::string pfp = dir + "/fin_phase.txt";
    {
        const int NPH = 5;
        const double pas = 10.0 * delta;
        FILE* fz = std::fopen(pfz.c_str(), "w");
        if (!fz) throw std::runtime_error("impossible d'ecrire " + pfz);
        FILE* fp = std::fopen(pfp.c_str(), "w");
        if (!fp) throw std::runtime_error("impossible d'ecrire " + pfp);
        std::fprintf(fz, "# etape 9 : position de fin par Z ; x_fin = x[n-1] - delta/A (cm/u, repere de l'ancrage) ; "
                         "dend = 10 A (x_fin - mediane du Z) (mm) ; rallonge = fraction des profils rallonges (dL > 0) ; "
                         "pente = d dend / d KE/A (mm par MeV/u)\n");
        std::fprintf(fz, "# colonnes : Z N A_moy xfin_med xfin_med_mm dend_q05 dend_q16 dend_q50 dend_q84 dend_q95 "
                         "dend_et rallonge pente erreur_pente keA_moy n_moy\n");
        std::fprintf(fp, "# etape 9 : dend (mm) par Z et case de phase ; phase = frac(L / pas), L = 10 A (x[0] - mediane "
                         "du Z) (mm), pas = %.3f mm ; dend = L - n pas a la discretisation pres (ecart max en console)\n", pas);
        std::fprintf(fp, "# colonnes : Z case phase_min phase_max N dend_q16 dend_q50 dend_q84 dend_moy dend_et\n");
        std::map<int, std::vector<size_t> > parZ;
        for (size_t i = 0; i < F.size(); ++i)
            if (!F[i].e.empty() && M.find(F[i].Z) != M.end()) parZ[F[i].Z].push_back(i);
        double ecart_max = 0.0;
        for (std::map<int, std::vector<size_t> >::const_iterator it = parZ.begin(); it != parZ.end(); ++it) {
            const int Z = it->first;
            const std::vector<size_t>& idx = it->second;
            const size_t N = idx.size();
            if (N < 2) continue;
            std::vector<double> xfin(N);
            double A_sum = 0.0, n_sum = 0.0, k_sum = 0.0, nral = 0.0;
            for (size_t r = 0; r < N; ++r) {
                const EtudeFrag& f = F[idx[r]];
                xfin[r] = f.x[f.n - 1] - delta / f.A;
                A_sum += f.A;
                n_sum += f.n;
                k_sum += f.keA;
                if (f.dL > 0.0) nral += 1.0;
            }
            std::vector<double> xs = xfin;
            std::sort(xs.begin(), xs.end());
            const double med = xs[N / 2];
            const double A_moy = A_sum / N, k_moy = k_sum / N;
            std::vector<double> d(N);
            std::vector<std::vector<double> > dph(NPH);
            Stat8 sd;
            double sku = 0.0, skk = 0.0, sdd = 0.0;
            for (size_t r = 0; r < N; ++r) {
                const EtudeFrag& f = F[idx[r]];
                d[r] = 10.0 * f.A * (xfin[r] - med);
                sd.add(d[r]);
                const double L = 10.0 * f.A * (f.x[0] - med);
                const double ph = frac8(L / pas);
                int b = (int)(ph * NPH);
                if (b >= NPH) b = NPH - 1;
                dph[b].push_back(d[r]);
                const double e = std::fabs((L - f.n * pas) - d[r]);
                if (e > ecart_max) ecart_max = e;
                const double u = f.keA - k_moy;
                sku += u * d[r];
                skk += u * u;
            }
            const double dm = sd.moy();
            double pente = NAN, epente = NAN;
            if (skk > 0.0 && N > 2) {
                pente = sku / skk;
                for (size_t r = 0; r < N; ++r) {
                    const double v = d[r] - dm - pente * (F[idx[r]].keA - k_moy);
                    sdd += v * v;
                }
                epente = std::sqrt(sdd / (double)(N - 2) / skk);
            }
            std::vector<double> ds = d;
            std::sort(ds.begin(), ds.end());
            std::fprintf(fz, "%d %ld %.2f %.7f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.5g %.3g %.4f %.2f\n", Z, (long)N,
                         A_moy, med, 10.0 * A_moy * med, quant7(ds, 0.05), quant7(ds, 0.16), quant7(ds, 0.5),
                         quant7(ds, 0.84), quant7(ds, 0.95), sd.et(), nral / N, pente, epente, k_moy, n_sum / N);
            for (int b = 0; b < NPH; ++b) {
                std::vector<double>& v = dph[b];
                std::sort(v.begin(), v.end());
                Stat8 s;
                for (size_t r = 0; r < v.size(); ++r) s.add(v[r]);
                if (v.size() < 2) {
                    std::fprintf(fp, "%d %d %.2f %.2f %ld nan nan nan nan nan\n", Z, b, (double)b / NPH,
                                 (double)(b + 1) / NPH, (long)v.size());
                    continue;
                }
                std::fprintf(fp, "%d %d %.2f %.2f %ld %.4f %.4f %.4f %.4f %.4f\n", Z, b, (double)b / NPH,
                             (double)(b + 1) / NPH, (long)v.size(), quant7(v, 0.16), quant7(v, 0.5), quant7(v, 0.84),
                             s.moy(), s.et());
            }
        }
        std::fclose(fz);
        std::fclose(fp);
        std::printf("[extrap] fin par Z : ecart max |(L - n pas) - dend| = %.3g mm (0 attendu a l'arrondi pres)\n",
                    ecart_max);
    }

    // --- effet du vertex sur les residus bruts r = q - mu (jeu 0) : m = indice du noeud depuis le vertex
    //     par case : moyenne et ecart-type de r sur les noeuds du corps (m >= extrap_m0) ;
    //     pour m < MV : z = (r - moyenne corps de la case) / ecart-type corps de la case (cases avec au moins
    //     n_min_pt noeuds du corps) ; moyenne et ecart-type de z par (Z, tranche, m), et toutes tranches
    {
        const int MV = 12;
        const int m0 = par.extrap_m0;
        const std::vector<double>& ei = par.incl_bornes;
        const int NI = (int)ei.size() - 1;
        const std::string pv = dir + "/vertex_cases.txt";
        FILE* fv = std::fopen(pv.c_str(), "w");
        if (!fv) throw std::runtime_error("impossible d'ecrire " + pv);
        std::fprintf(fv, "# etape 9 : residus bruts r = q - mu par case, tous les noeuds et noeuds du corps (indice depuis le "
                         "vertex >= %d)\n", m0);
        std::fprintf(fv, "# colonnes : Z x eps nmu rn sres rn_corps mres_corps sres_corps\n");
        const std::string pg = dir + "/vertex_g.txt";
        FILE* fg = std::fopen(pg.c_str(), "w");
        if (!fg) throw std::runtime_error("impossible d'ecrire " + pg);
        std::fprintf(fg, "# etape 9 : z = (r - moyenne corps de la case) / ecart-type corps de la case, par indice m depuis le "
                         "vertex ; Z = 0 : tous les Z ; tranche = -1 : toutes les tranches\n");
        std::fprintf(fg, "# colonnes : Z tranche m N moyenne_z ecart_type_z\n");
        std::map<int, std::vector<size_t> > parZ;
        for (size_t i = 0; i < F.size(); ++i)
            if (!F[i].r.empty() && F[i].b.size() == (size_t)F[i].n) parZ[F[i].Z].push_back(i);
        // [tranche + 1][m] : toutes Z
        std::vector<std::vector<Stat8> > tot(NI + 1, std::vector<Stat8>(MV));
        std::vector<double> rap_corps, rap_tous;
        for (std::map<int, ZMoyenne>::const_iterator it = M.begin(); it != M.end(); ++it) {
            const int Z = it->first;
            const ZMoyenne& Mz = it->second;
            const size_t G = Mz.xg.size();
            const std::vector<double> e = eps_grille(Mz, par.W_eV);
            std::vector<Stat8> corps(G);
            const std::vector<size_t>& idx = parZ[Z];
            for (size_t r = 0; r < idx.size(); ++r) {
                const EtudeFrag& f = F[idx[r]];
                for (int m = m0; m < f.n; ++m) {
                    const int b = f.b[m];
                    if (b >= 0 && b < (int)G && f.r[m] == f.r[m]) corps[b].add(f.r[m]);
                }
            }
            double sres_ref = NAN, sc_ref = NAN;   // mediane du plateau (cases ou nmu >= 0.8 max), pour les rapports
            {
                long nmax = 0;
                for (size_t g = 0; g < G; ++g) if (Mz.nmu[g] > nmax) nmax = Mz.nmu[g];
                std::vector<double> a, b;
                for (size_t g = 0; g < G; ++g)
                    if (Mz.nmu[g] >= 0.8 * nmax && e[g] >= 0.2 && corps[g].n >= par.n_min_pt) {
                        a.push_back(Mz.sres[g]);
                        b.push_back(corps[g].et());
                    }
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                sres_ref = quant7(a, 0.5);
                sc_ref = quant7(b, 0.5);
            }
            double der_c = NAN, der_t = NAN;
            for (size_t g = 0; g < G; ++g) {
                std::fprintf(fv, "%d %.6f %.5f %ld %ld %.6e %ld %.6e %.6e\n", Z, Mz.xg[g], e[g], Mz.nmu[g], Mz.rn[g],
                             Mz.sres[g], (long)corps[g].n, corps[g].moy(), corps[g].et());
                if (corps[g].n >= par.n_min_pt && e[g] == e[g]) der_c = corps[g].et() / sc_ref;
                if (Mz.rn[g] >= par.n_min_pt && Mz.sres[g] == Mz.sres[g] && e[g] == e[g]) der_t = Mz.sres[g] / sres_ref;
            }
            rap_corps.push_back(der_c);
            rap_tous.push_back(der_t);
            std::vector<std::vector<Stat8> > sz(NI + 1, std::vector<Stat8>(MV));
            for (size_t r = 0; r < idx.size(); ++r) {
                const EtudeFrag& f = F[idx[r]];
                const int t = tranche7(ei, f.incl);
                for (int m = 0; m < MV && m < f.n; ++m) {
                    const int b = f.b[m];
                    if (b < 0 || b >= (int)G || !(f.r[m] == f.r[m]) || corps[b].n < par.n_min_pt) continue;
                    const double sd = corps[b].et();
                    if (!(sd > 0.0)) continue;
                    const double z = (f.r[m] - corps[b].moy()) / sd;
                    sz[0][m].add(z);
                    tot[0][m].add(z);
                    if (t >= 0) { sz[t + 1][m].add(z); tot[t + 1][m].add(z); }
                }
            }
            for (int t = 0; t <= NI; ++t)
                for (int m = 0; m < MV; ++m)
                    std::fprintf(fg, "%d %d %d %ld %.4f %.4f\n", Z, t - 1, m, (long)sz[t][m].n, sz[t][m].moy(), sz[t][m].et());
        }
        for (int t = 0; t <= NI; ++t)
            for (int m = 0; m < MV; ++m)
                std::fprintf(fg, "0 %d %d %ld %.4f %.4f\n", t - 1, m, (long)tot[t][m].n, tot[t][m].moy(), tot[t][m].et());
        std::fclose(fv);
        std::fclose(fg);
        std::printf("[vertex] z = (r - moyenne corps) / ecart-type corps de la case (corps : m >= %d), tous les Z ; "
                    "ecart-type de z (moyenne de z) par m depuis le vertex :\n", m0);
        for (int t = 0; t <= NI; ++t) {
            if (t == 0) std::printf("  toutes      :");
            else std::printf("  incl %2.0f-%-3.0f:", ei[t - 1], ei[t]);
            for (int m = 0; m < MV; ++m) std::printf(" %.2f(%+.2f)", tot[t][m].et(), tot[t][m].moy());
            std::printf("\n");
        }
        std::sort(rap_corps.begin(), rap_corps.end());
        std::sort(rap_tous.begin(), rap_tous.end());
        std::printf("[vertex] derniere case mesuree / plateau, par Z (mediane, min, max) : tous les noeuds %.2f (%.2f, %.2f) ; "
                    "noeuds du corps %.2f (%.2f, %.2f)\n", quant7(rap_tous, 0.5), rap_tous.front(), rap_tous.back(),
                    quant7(rap_corps, 0.5), rap_corps.front(), rap_corps.back());
        std::printf("[vertex] fichiers : %s, %s\n", pv.c_str(), pg.c_str());
    }
    std::printf("[extrap] fichiers : %s, %s (lois et test de fausse extrapolation : etude_extrap.py)\n", pc.c_str(),
                pm.c_str());
    std::printf("[extrap] fichiers : %s, %s, %s (extrapolation en Z : etude_trace11.py)\n", pff.c_str(), pfz.c_str(),
                pfp.c_str());
}
