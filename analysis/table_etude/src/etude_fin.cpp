#include "etude_fin.hpp"
#include "etude_residus.hpp"
#include "etude_recomb.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

// position (cm depuis le vertex) du dernier passage sous frac x max des n premiers points de q ;
// NaN si le profil ne redescend pas sous ce seuil avant le dernier point
static double pos_chute(const std::vector<double>& q, int n, double delta, double frac)
{
    double top = 0.0;
    for (int m = 0; m < n; ++m)
        if (q[m] > top) top = q[m];
    if (!(top > 0.0)) return NAN;
    const double thr = frac * top;
    int j = -1;
    for (int m = 0; m < n; ++m)
        if (q[m] >= thr) j = m;
    if (j < 0 || j >= n - 1) return NAN;
    const double q0 = q[j], q1 = q[j + 1];
    return (j + (q0 - thr) / (q0 - q1)) * delta;
}

// accumulateur moyenne / ecart-type
struct Acc {
    double n, s, s2;
    Acc() : n(0.0), s(0.0), s2(0.0) {}
    void add(double v) { if (v == v) { n += 1.0; s += v; s2 += v * v; } }
    double moy() const { return n > 0.0 ? s / n : NAN; }
    double et() const {
        if (n < 2.0) return NAN;
        const double m = s / n;
        const double v = s2 / n - m * m;
        return v > 0.0 ? std::sqrt(v) : 0.0;
    }
};

struct Tranche {
    long n, n_ral, n_nan10, n_pred_ko, n_poscut, n_ecart;
    Acc ncut, ncut_ral, nzf, d10, d10_ral, d25, nzi, guide, qder, qder_ral;
    double arr_min, arr_max;
    Tranche() : n(0), n_ral(0), n_nan10(0), n_pred_ko(0), n_poscut(0), n_ecart(0), arr_min(1e300), arr_max(-1e300) {}
};

void etude_fin(const std::vector<EtudeFrag>& F, double delta, const EtudeParams& par, const std::string& dir)
{
    const double deg = 0.017453292519943295;
    const std::vector<double>& B = par.incl_bornes;
    const int NT = (int)B.size() - 1;
    std::vector<Tranche> T(NT + 1);                 // derniere = toutes tranches
    long n_stocke = 0;                              // fragments avec end_pos10 lu dans le fichier

    const std::string path = dir + "/fin_profils.txt";
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    std::fprintf(f, "# etape 6 : fin des profils reconstruits (delta = %g cm)\n", delta);
    std::fprintf(f, "# colonnes : evenement fragment Z A n n_grid n_cut n_pos_cut incl(deg) u_xy L_base(cm) dL(cm) n_pred "
                    "arrondi(mm) nz_fin nz_int end10(cm) d10(mm) d25(mm) q_der/q_max qmax(e-/cm) ecart10(mm)\n");
    std::vector<double> qx;
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& e = F[i];
        const int n = e.n;
        int nzf = 0;
        while (nzf < n && e.q[n - 1 - nzf] == 0.0) ++nzf;
        int nzi = 0;
        for (int m = 0; m < n - nzf; ++m)
            if (e.q[m] == 0.0) ++nzi;
        double qmax = 0.0;
        for (int m = 0; m < n; ++m)
            if (e.q[m] > qmax) qmax = e.q[m];
        // recalcul : profil sauve + zero au premier noeud coupe (s'il y en a un)
        qx.assign(e.q.begin(), e.q.begin() + n);
        if (e.n_cut > 0) qx.push_back(0.0);
        const int nx = (int)qx.size();
        const double l10r = pos_chute(qx, nx, delta, 0.10);
        const double l25r = pos_chute(qx, nx, delta, 0.25);
        const bool stocke = (e.end10 == e.end10);
        if (stocke) ++n_stocke;
        const double l10 = stocke ? e.end10 : l10r;
        const double l25 = (e.end25 == e.end25) ? e.end25 : l25r;
        const double ecart10 = (stocke && l10r == l10r) ? 10.0 * (l10r - e.end10) : NAN;
        const double lder = (n - 1) * delta;
        const double d10 = (l10 == l10) ? 10.0 * (lder - l10) : NAN;
        const double d25 = (l25 == l25) ? 10.0 * (lder - l25) : NAN;
        const double qder = (qmax > 0.0) ? e.q[n - 1] / qmax : NAN;
        const double Ltot = e.L_base + e.dL;
        int n_pred = (int)std::ceil(Ltot / delta - 1.0e-9) + 1;
        if (n_pred < 1) n_pred = 1;
        const double arr = 10.0 * ((e.n_grid - 1) * delta - Ltot);
        const double uxy = std::cos(e.incl * deg);
        std::fprintf(f, "%ld %d %d %d %d %d %d %d %.3f %.5f %.5f %.4f %d %.4f %d %d %.5f %.4f %.4f %.5f %.6e %.5f\n",
                     e.ev, e.k, e.Z, e.A, n, e.n_grid, e.n_cut, e.n_pos_cut, e.incl, uxy, e.L_base, e.dL, n_pred, arr,
                     nzf, nzi, l10, d10, d25, qder, qmax, ecart10);

        int t = -1;
        for (int k = 0; k < NT; ++k)
            if (e.incl >= B[k] && e.incl < B[k + 1]) { t = k; break; }
        if (t < 0 && NT > 0 && e.incl == B[NT]) t = NT - 1;
        for (int pass = 0; pass < 2; ++pass) {
            const int tt = (pass == 0) ? t : NT;
            if (tt < 0) continue;
            Tranche& R = T[tt];
            const bool ral = e.dL > 0.0;
            ++R.n;
            if (ral) ++R.n_ral;
            if (!(d10 == d10)) ++R.n_nan10;
            if (n_pred != e.n_grid) ++R.n_pred_ko;
            if (e.n_pos_cut > 0) ++R.n_poscut;
            if (ecart10 == ecart10 && std::fabs(ecart10) > 0.01) ++R.n_ecart;
            if (arr < R.arr_min) R.arr_min = arr;
            if (arr > R.arr_max) R.arr_max = arr;
            R.nzi.add(nzi);
            R.nzf.add(nzf);
            if (ral) { R.ncut_ral.add(e.n_cut); R.d10_ral.add(d10); R.qder_ral.add(qder); }
            else {
                R.ncut.add(e.n_cut);
                R.d10.add(d10);
                R.d25.add(d25);
                R.qder.add(qder);
                R.guide.add(10.0 * par.pad_pitch_cm / std::sqrt(12.0) / (uxy > 0.05 ? uxy : 0.05));
            }
        }
    }
    std::fclose(f);

    const std::string pr = dir + "/resume_fin.txt";
    FILE* g = std::fopen(pr.c_str(), "w");
    if (!g) throw std::runtime_error("impossible d'ecrire " + pr);
    FILE* outs[2] = {stdout, g};
    for (int o = 0; o < 2; ++o) {
        FILE* h = outs[o];
        std::fprintf(h, "[etape 6] fin des profils : %ld fragments (delta = %g cm) ; end_pos10 lu dans le fichier pour %ld ; "
                        "non rallonges / rallonges (dL > 0) separes\n", (long)F.size(), delta, n_stocke);
        std::fprintf(h, "  tranche      N   rallonges  n_cut moy (et)  n_cut ral.  n_pos_cut>0   d10 moy (et) mm  "
                        "d25 moy (et) mm  d10 ral. mm  guide mm  q_der/q_max  q_der ral.  nz_fin moy  nz_int moy  "
                        "d10 NaN  n_grid!=n_pred  |ecart10|>0.01mm  arrondi min..max mm\n");
        for (int t = 0; t <= NT; ++t) {
            const Tranche& R = T[t];
            if (R.n == 0) continue;
            char nom[32];
            if (t < NT) std::snprintf(nom, sizeof(nom), "%2.0f-%2.0f", B[t], B[t + 1]);
            else std::snprintf(nom, sizeof(nom), "toutes");
            std::fprintf(h, "  %-8s %7ld  %6.2f %%   %5.2f (%4.2f)     %5.2f      %6.2f %%    %5.2f (%4.2f)    %5.2f (%4.2f)"
                            "     %5.2f      %5.2f      %6.3f       %6.3f       %6.3f      %6.3f    %6ld     %6ld           %6ld"
                            "         %.2f..%.2f\n",
                         nom, R.n, 100.0 * R.n_ral / R.n, R.ncut.moy(), R.ncut.et(), R.ncut_ral.moy(),
                         100.0 * R.n_poscut / R.n, R.d10.moy(), R.d10.et(), R.d25.moy(), R.d25.et(), R.d10_ral.moy(),
                         R.guide.moy(), R.qder.moy(), R.qder_ral.moy(), R.nzf.moy(), R.nzi.moy(), R.n_nan10,
                         R.n_pred_ko, R.n_ecart, R.arr_min, R.arr_max);
        }
        std::fprintf(h, "  fichier par fragment : %s\n", path.c_str());
    }
    std::fclose(g);
}

// ===========================================================================
// etape 7 : distribution de la position de fin (dend) par classe -- voir etude_fin.hpp
// ===========================================================================

// moments : moyenne, ecart-type, asymetrie, aplatissement (exces) ; pente et ecart-type residuel de y contre x
struct Mom7 {
    double n, s1, s2, s3, s4, sx, sxx, sxy;
    Mom7() : n(0), s1(0), s2(0), s3(0), s4(0), sx(0), sxx(0), sxy(0) {}
    void add(double y, double x)
    {
        n += 1; s1 += y; s2 += y * y; s3 += y * y * y; s4 += y * y * y * y;
        sx += x; sxx += x * x; sxy += x * y;
    }
    void calc(double& m, double& sd, double& sk, double& ku, double& pente, double& sd_res) const
    {
        m = sd = sk = ku = pente = sd_res = NAN;
        if (n < 3) return;
        m = s1 / n;
        const double v = s2 / n - m * m;
        if (!(v > 0.0)) return;
        sd = std::sqrt(v);
        const double m3 = s3 / n - 3 * m * s2 / n + 2 * m * m * m;
        const double m4 = s4 / n - 4 * m * s3 / n + 6 * m * m * s2 / n - 3 * m * m * m * m;
        sk = m3 / (v * sd);
        ku = m4 / (v * v) - 3.0;
        const double mx = sx / n, vx = sxx / n - mx * mx, cxy = sxy / n - mx * m;
        if (vx > 0.0) {
            pente = cxy / vx;
            const double vr = v - cxy * cxy / vx;
            sd_res = vr > 0.0 ? std::sqrt(vr) : 0.0;
        }
    }
};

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

void etude_fin7(const std::vector<EtudeFrag>& F, double delta, const EtudeParams& par, const std::string& dir)
{
    const std::vector<double>& ei = par.incl_bornes;
    const int NI = (int)ei.size() - 1;
    const int NR = 3;                                  // regions en KE/A
    // --- dend (mm le long de la trace) par rapport a la fin mediane du Z, comme l'etape 5 ;
    //     fragments avec residus (Z retenus) et dans les tranches d'inclinaison
    std::map<int, std::vector<double> > xz;
    for (size_t i = 0; i < F.size(); ++i)
        if (!F[i].e.empty()) xz[F[i].Z].push_back(F[i].x[F[i].n - 1] - delta / F[i].A);
    std::map<int, double> med;
    for (std::map<int, std::vector<double> >::iterator it = xz.begin(); it != xz.end(); ++it) {
        std::vector<double> v = it->second;
        std::sort(v.begin(), v.end());
        med[it->first] = v[v.size() / 2];
    }
    std::vector<double> dend(F.size(), NAN);
    std::vector<int> tr(F.size(), -1);
    std::map<int, std::vector<size_t> > parZ;
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.e.empty()) continue;
        tr[i] = tranche7(ei, f.incl);
        if (tr[i] < 0) continue;
        dend[i] = 10.0 * f.A * (f.x[f.n - 1] - delta / f.A - med[f.Z]);
        parZ[f.Z].push_back(i);
    }
    const double quantif = 10.0 * delta / std::sqrt(12.0);   // mm : double arrondi a la grille (pas delta)

    const std::string pc = dir + "/fin_classes.txt";
    FILE* fc = std::fopen(pc.c_str(), "w");
    if (!fc) throw std::runtime_error("impossible d'ecrire " + pc);
    std::fprintf(fc, "# etape 7 : position de fin dend (mm le long de la trace, par rapport a la fin mediane du Z) par classe\n");
    std::fprintf(fc, "# groupe = Z +- dz (dz : premiere valeur de fin_dz_liste qui donne au moins fin_n_min fragments non rallonges\n");
    std::fprintf(fc, "#   dans chaque (region, tranche)) ; regions en KE/A apparent a effectifs egaux dans le groupe\n");
    std::fprintf(fc, "# colonnes : Z dz ok region keA_min keA_max tranche rallonge N frac_rallonges moyenne(mm) sigma(mm) "
                     "asymetrie aplatissement pente(mm par MeV/u) sigma_residuel(mm) sigma_x(cm/u)\n");

    // distribution reduite : chaque fragment compte une fois, dans la classe de son propre Z
    std::vector<std::vector<double> > red(NI + 2);       // [tranche] non rallonges ; [NI] tous non rallonges ; [NI+1] rallonges
    std::vector<double> sig_mm, sig_x;                   // sigma des classes non rallongees (uniformite entre groupes)
    long n_groupes = 0, n_groupes_ko = 0;
    std::map<int, int> dz_util;
    for (std::map<int, std::vector<size_t> >::const_iterator iz = parZ.begin(); iz != parZ.end(); ++iz) {
        const int Z = iz->first;
        std::vector<size_t> g;
        std::vector<double> bornes(NR + 1);
        int dz = 0;
        bool ok = false;
        for (size_t l = 0; l < par.fin_dz_liste.size(); ++l) {
            dz = (int)par.fin_dz_liste[l];
            g.clear();
            for (int z = Z - dz; z <= Z + dz; ++z) {
                std::map<int, std::vector<size_t> >::const_iterator it = parZ.find(z);
                if (it != parZ.end()) g.insert(g.end(), it->second.begin(), it->second.end());
            }
            std::vector<double> k(g.size());
            for (size_t r = 0; r < g.size(); ++r) k[r] = F[g[r]].keA;
            std::sort(k.begin(), k.end());
            bornes[0] = k.front();
            bornes[NR] = k.back();
            for (int r = 1; r < NR; ++r) bornes[r] = quant7(k, (double)r / NR);
            std::vector<long> cnt(NR * NI, 0);
            for (size_t r = 0; r < g.size(); ++r) {
                if (F[g[r]].dL > 0.0) continue;
                int ir = 0;
                while (ir < NR - 1 && F[g[r]].keA >= bornes[ir + 1]) ++ir;
                ++cnt[ir * NI + tr[g[r]]];
            }
            long cmin = cnt[0];
            for (size_t c = 1; c < cnt.size(); ++c) if (cnt[c] < cmin) cmin = cnt[c];
            if (cmin >= par.fin_n_min) { ok = true; break; }
        }
        ++n_groupes;
        if (!ok) ++n_groupes_ko;
        dz_util[ok ? dz : -1]++;
        // moments par (region, tranche, rallonge)
        std::vector<Mom7> mo(NR * NI * 2), mx(NR * NI * 2);
        for (size_t r = 0; r < g.size(); ++r) {
            const EtudeFrag& f = F[g[r]];
            int ir = 0;
            while (ir < NR - 1 && f.keA >= bornes[ir + 1]) ++ir;
            const int c = (ir * NI + tr[g[r]]) * 2 + (f.dL > 0.0 ? 1 : 0);
            mo[c].add(dend[g[r]], f.keA);
            mx[c].add(dend[g[r]] / (10.0 * f.A), f.keA);
        }
        std::vector<double> moy(mo.size(), NAN), sd(mo.size(), NAN);
        for (int ir = 0; ir < NR; ++ir)
            for (int t = 0; t < NI; ++t)
                for (int s = 0; s < 2; ++s) {
                    const int c = (ir * NI + t) * 2 + s;
                    double m, sdv, sk, ku, pe, sr, mxm, sx, a, b, cc, d;
                    mo[c].calc(m, sdv, sk, ku, pe, sr);
                    mx[c].calc(mxm, sx, a, b, cc, d);
                    moy[c] = m;
                    sd[c] = sdv;
                    const double ntot = mo[(ir * NI + t) * 2].n + mo[(ir * NI + t) * 2 + 1].n;
                    const double fr = ntot > 0 ? mo[(ir * NI + t) * 2 + 1].n / ntot : NAN;
                    std::fprintf(fc, "%d %d %d %d %.4f %.4f %d %d %ld %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.6f\n", Z, dz,
                                 ok ? 1 : 0, ir, bornes[ir], bornes[ir + 1], t, s, (long)mo[c].n, fr, m, sdv, sk, ku, pe,
                                 sr, sx);
                    if (s == 0 && sdv == sdv) { sig_mm.push_back(sdv); sig_x.push_back(sx); }
                }
        // distribution reduite : fragments du Z lui-meme
        for (size_t r = 0; r < iz->second.size(); ++r) {
            const size_t i = iz->second[r];
            const EtudeFrag& f = F[i];
            int ir = 0;
            while (ir < NR - 1 && f.keA >= bornes[ir + 1]) ++ir;
            const int s = f.dL > 0.0 ? 1 : 0;
            const int c = (ir * NI + tr[i]) * 2 + s;
            if (!(sd[c] > 0.0) || mo[c].n < 20) continue;
            const double z = (dend[i] - moy[c]) / sd[c];
            if (s == 0) { red[tr[i]].push_back(z); red[NI].push_back(z); }
            else red[NI + 1].push_back(z);
        }
    }
    std::fclose(fc);

    // --- distribution reduite : quantiles et moments
    const std::string pr = dir + "/fin_reduite.txt";
    FILE* fr = std::fopen(pr.c_str(), "w");
    if (!fr) throw std::runtime_error("impossible d'ecrire " + pr);
    std::fprintf(fr, "# etape 7 : distribution reduite z = (dend - moyenne de la classe) / sigma de la classe, chaque "
                     "fragment dans la classe de son Z\n");
    std::fprintf(fr, "# colonnes : p  gauss(p)  tous_non_rallonges");
    for (int t = 0; t < NI; ++t) std::fprintf(fr, "  tranche%d", t);
    std::fprintf(fr, "  rallonges\n");
    std::vector<int> ordre;
    ordre.push_back(NI);
    for (int t = 0; t < NI; ++t) ordre.push_back(t);
    ordre.push_back(NI + 1);
    for (size_t k = 0; k < red.size(); ++k) std::sort(red[k].begin(), red[k].end());
    std::vector<double> ps;
    ps.push_back(0.001);
    ps.push_back(0.005);
    for (int j = 1; j <= 99; ++j) ps.push_back(j / 100.0);
    ps.push_back(0.995);
    ps.push_back(0.999);
    for (size_t j = 0; j < ps.size(); ++j) {
        // quantile gaussien par bissection sur erf
        double lo = -8, hi = 8;
        for (int it = 0; it < 80; ++it) {
            const double mi = 0.5 * (lo + hi);
            if (0.5 * (1.0 + std::erf(mi / std::sqrt(2.0))) < ps[j]) lo = mi; else hi = mi;
        }
        std::fprintf(fr, "%.3f %.4f", ps[j], 0.5 * (lo + hi));
        for (size_t k = 0; k < ordre.size(); ++k) std::fprintf(fr, " %.4f", quant7(red[ordre[k]], ps[j]));
        std::fprintf(fr, "\n");
    }
    std::fclose(fr);

    // --- console
    std::printf("[fin] groupes de Z : %ld, sans assez de statistique meme a la plus grande fenetre %ld ; fenetre utilisee :",
                n_groupes, n_groupes_ko);
    for (std::map<int, int>::const_iterator it = dz_util.begin(); it != dz_util.end(); ++it)
        if (it->first >= 0) std::printf(" +-%d : %d", it->first, it->second);
    std::printf("\n");
    {
        std::vector<double> a = sig_mm, b = sig_x;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        double ma = 0, va = 0, mb = 0, vb = 0;
        for (size_t i = 0; i < a.size(); ++i) { ma += a[i]; va += a[i] * a[i]; mb += b[i]; vb += b[i] * b[i]; }
        const double n = a.size();
        ma /= n; mb /= n;
        va = std::sqrt(std::max(0.0, va / n - ma * ma)); vb = std::sqrt(std::max(0.0, vb / n - mb * mb));
        std::printf("[fin] sigma des classes non rallongees : en mm mediane %.3f (10 %% %.3f, 90 %% %.3f), dispersion "
                    "relative %.1f %% ; en x (cm/u) mediane %.5f, dispersion relative %.1f %% ; double arrondi a la grille "
                    "delta/racine(12) = %.3f mm\n", quant7(a, 0.5), quant7(a, 0.1), quant7(a, 0.9), 100.0 * va / ma,
                    quant7(b, 0.5), 100.0 * vb / mb, quantif);
    }
    const char* nom[3] = {"non rallonges", "", "rallonges"};
    for (size_t k = 0; k < ordre.size(); ++k) {
        const std::vector<double>& v = red[ordre[k]];
        double s1 = 0, s2 = 0, s3 = 0, s4 = 0;
        for (size_t i = 0; i < v.size(); ++i) { s1 += v[i]; s2 += v[i] * v[i]; s3 += v[i] * v[i] * v[i]; s4 += v[i] * v[i] * v[i] * v[i]; }
        const double n = v.size(), m = s1 / n, var = s2 / n - m * m;
        const double sk = (s3 / n - 3 * m * s2 / n + 2 * m * m * m) / (var * std::sqrt(var));
        const double ku = (s4 / n - 4 * m * s3 / n + 6 * m * m * s2 / n - 3 * m * m * m * m) / (var * var) - 3.0;
        char lab[64];
        if (ordre[k] == NI) std::snprintf(lab, sizeof(lab), "%s", nom[0]);
        else if (ordre[k] == NI + 1) std::snprintf(lab, sizeof(lab), "%s", nom[2]);
        else std::snprintf(lab, sizeof(lab), "tranche %.0f-%.0f", ei[ordre[k]], ei[ordre[k] + 1]);
        std::printf("[fin] reduite %-16s : N %7ld  asymetrie %+.3f  aplatissement %+.3f  ; quantiles 0.1 %% / 1 %% / 99 %% "
                    "/ 99.9 %% : %+.2f %+.2f %+.2f %+.2f (gaussienne -3.09 -2.33 +2.33 +3.09)\n", lab, (long)v.size(), sk, ku,
                    quant7(v, 0.001), quant7(v, 0.01), quant7(v, 0.99), quant7(v, 0.999));
    }
    std::printf("[fin] fichiers : %s, %s\n", pc.c_str(), pr.c_str());
}

// ===========================================================================
// etape 8 : test du tirage de n (position de fin) -- voir etude_fin.hpp
// ===========================================================================

static double frac8(double v) { return v - std::floor(v); }

// distance circulaire entre deux phases dans [0, 1[
static double dphase8(double a, double b)
{
    const double d = std::fabs(a - b);
    return d < 0.5 ? d : 1.0 - d;
}

// test du chi2 a deux echantillons sur des histogrammes d'entiers (cases avec r + g >= 5) ; renvoie chi2 / ndf
static double chi2_8(const std::map<int, double>& r, const std::map<int, double>& g, double Nr, double Ng, int& ndf)
{
    std::map<int, int> cles;
    for (std::map<int, double>::const_iterator it = r.begin(); it != r.end(); ++it) cles[it->first] = 1;
    for (std::map<int, double>::const_iterator it = g.begin(); it != g.end(); ++it) cles[it->first] = 1;
    const double a = std::sqrt(Ng / Nr), b = std::sqrt(Nr / Ng);
    double c2 = 0.0;
    int nb = 0;
    for (std::map<int, int>::const_iterator it = cles.begin(); it != cles.end(); ++it) {
        std::map<int, double>::const_iterator ir = r.find(it->first), ig = g.find(it->first);
        const double ri = ir == r.end() ? 0.0 : ir->second, gi = ig == g.end() ? 0.0 : ig->second;
        if (ri + gi < 5.0) continue;
        c2 += (a * ri - b * gi) * (a * ri - b * gi) / (ri + gi);
        ++nb;
    }
    ndf = nb - 1;
    return ndf > 0 ? c2 / ndf : NAN;
}

struct Stat8 {
    double n, s, s2;
    Stat8() : n(0), s(0), s2(0) {}
    void add(double v) { n += 1; s += v; s2 += v * v; }
    double moy() const { return n > 0 ? s / n : NAN; }
    double et() const { if (n < 2) return NAN; const double m = s / n; const double v = s2 / n - m * m; return v > 0 ? std::sqrt(v) : 0.0; }
};

void etude_fin8(const std::vector<EtudeFrag>& F, double delta, const EtudeParams& par, const std::string& dir)
{
    const std::vector<double>& ei = par.incl_bornes;
    const int NI = (int)ei.size() - 1;
    const int NR = 3;
    const int NT = par.fin_n_tirages;
    const double D = 10.0 * delta;                     // pas des noeuds le long de la trace (mm)
    // --- fin mediane de chaque Z sur les donneurs (evenements impairs)
    std::map<int, std::vector<double> > xz;
    for (size_t i = 0; i < F.size(); ++i)
        if (!F[i].e.empty() && F[i].ev % 2 == 1) xz[F[i].Z].push_back(F[i].x[F[i].n - 1] - delta / F[i].A);
    std::map<int, double> med;
    for (std::map<int, std::vector<double> >::iterator it = xz.begin(); it != xz.end(); ++it) {
        std::vector<double> v = it->second;
        std::sort(v.begin(), v.end());
        med[it->first] = v[v.size() / 2];
    }
    // --- L (distance vertex - fin mediane du Z, mm) et dend pour tous les fragments dont le Z a des donneurs
    std::vector<double> L(F.size(), NAN), dend(F.size(), NAN);
    std::vector<int> tr(F.size(), -1);
    std::map<int, std::vector<size_t> > donZ;          // donneurs (impairs) par Z
    std::vector<size_t> cibles;                         // cibles (paires)
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.e.empty() || med.find(f.Z) == med.end()) continue;
        tr[i] = tranche7(ei, f.incl);
        if (tr[i] < 0) continue;
        L[i] = 10.0 * f.A * (f.x[0] - med[f.Z]);
        dend[i] = 10.0 * f.A * (f.x[f.n - 1] - delta / f.A - med[f.Z]);
        if (f.ev % 2 == 1) donZ[f.Z].push_back(i);
        else cibles.push_back(i);
    }
    // --- classes (groupe de Z, region de KE/A, tranche) construites sur les donneurs, pour chaque Z
    struct Groupe { int dz; bool ok; std::vector<double> bornes; std::vector<std::vector<size_t> > cl; };
    std::map<int, Groupe> G;
    for (std::map<int, std::vector<size_t> >::const_iterator iz = donZ.begin(); iz != donZ.end(); ++iz) {
        const int Z = iz->first;
        Groupe gr;
        gr.bornes.assign(NR + 1, 0.0);
        std::vector<size_t> g;
        for (size_t l = 0; l < par.fin_dz_liste.size(); ++l) {
            gr.dz = (int)par.fin_dz_liste[l];
            g.clear();
            for (int z = Z - gr.dz; z <= Z + gr.dz; ++z) {
                std::map<int, std::vector<size_t> >::const_iterator it = donZ.find(z);
                if (it != donZ.end()) g.insert(g.end(), it->second.begin(), it->second.end());
            }
            std::vector<double> k(g.size());
            for (size_t r = 0; r < g.size(); ++r) k[r] = F[g[r]].keA;
            std::sort(k.begin(), k.end());
            gr.bornes[0] = k.front();
            gr.bornes[NR] = k.back();
            for (int r = 1; r < NR; ++r) gr.bornes[r] = quant7(k, (double)r / NR);
            std::vector<long> cnt(NR * NI, 0);
            for (size_t r = 0; r < g.size(); ++r) {
                if (F[g[r]].dL > 0.0) continue;
                int ir = 0;
                while (ir < NR - 1 && F[g[r]].keA >= gr.bornes[ir + 1]) ++ir;
                ++cnt[ir * NI + tr[g[r]]];
            }
            long cmin = cnt[0];
            for (size_t c = 1; c < cnt.size(); ++c) if (cnt[c] < cmin) cmin = cnt[c];
            gr.ok = (cmin >= par.fin_n_min);
            if (gr.ok) break;
        }
        gr.cl.assign(NR * NI, std::vector<size_t>());
        for (size_t r = 0; r < g.size(); ++r) {
            int ir = 0;
            while (ir < NR - 1 && F[g[r]].keA >= gr.bornes[ir + 1]) ++ir;
            gr.cl[ir * NI + tr[g[r]]].push_back(g[r]);
        }
        G[Z] = gr;
    }

    // --- tirages : avec phase (methode proposee) et sans phase (comparaison) ; NT tirages par cible
    std::mt19937 rng((unsigned)(par.seed + 8888));
    // k = n - arrondi(L / D) ; histogrammes par classe [Z][classe] et globaux [tranche ou NI = tous]
    std::map<long, std::map<int, double> > hr, hp, hn;
    std::vector<std::map<int, double> > gr_r(NI + 1), gr_p(NI + 1), gr_n(NI + 1);
    std::map<long, Stat8> kr, kp, kn;
    std::map<long, double> ralr, ralp, nr8;
    const int NP = 5;                                  // tranches de phase
    std::vector<Stat8> ph_r(NP), ph_p(NP), ph_n(NP);
    std::vector<double> ral_t_r(NI, 0.0), ral_t_p(NI, 0.0), n_t(NI, 0.0);
    long n_cibles = 0, n_hors = 0, n_elargi = 0;
    double s_fen = 0.0;
    for (size_t c = 0; c < cibles.size(); ++c) {
        const size_t i = cibles[c];
        const EtudeFrag& f = F[i];
        std::map<int, Groupe>::const_iterator ig = G.find(f.Z);
        if (ig == G.end()) continue;
        const Groupe& gr = ig->second;
        int ir = 0;
        while (ir < NR - 1 && f.keA >= gr.bornes[ir + 1]) ++ir;
        if (f.keA < gr.bornes[0] || f.keA > gr.bornes[NR]) ++n_hors;
        const int cl = ir * NI + tr[i];
        const std::vector<size_t>& don = gr.cl[cl];
        if (don.empty()) continue;
        ++n_cibles;
        const long cle = (long)f.Z * 100 + cl;
        const double Lt = L[i];
        const double phi = frac8(Lt / D);
        const int n0 = (int)std::floor(Lt / D + 0.5);
        // reel
        const int k_r = f.n - n0;
        hr[cle][k_r] += 1.0;
        gr_r[tr[i]][k_r] += 1.0;
        gr_r[NI][k_r] += 1.0;
        kr[cle].add(k_r);
        nr8[cle] += 1.0;
        ralr[cle] += f.dL > 0.0 ? 1.0 : 0.0;
        ral_t_r[tr[i]] += f.dL > 0.0 ? 1.0 : 0.0;
        n_t[tr[i]] += 1.0;
        const int ip = std::min(NP - 1, (int)(phi * NP));
        ph_r[ip].add(dend[i]);
        // candidats a phase proche (fenetre elargie si besoin)
        double w = par.fin_phase;
        std::vector<size_t> cand;
        for (;;) {
            cand.clear();
            for (size_t r = 0; r < don.size(); ++r)
                if (dphase8(frac8(dend[don[r]] / D), phi) <= w) cand.push_back(don[r]);
            if ((int)cand.size() >= par.fin_k_min || w >= 0.5) break;
            w *= 2.0;
            ++n_elargi;
        }
        s_fen += w;
        if (cand.empty()) cand = don;
        std::uniform_int_distribution<size_t> Uc(0, cand.size() - 1), Ud(0, don.size() - 1);
        for (int t = 0; t < NT; ++t) {
            // avec phase
            const size_t d = cand[Uc(rng)];
            const int ng = (int)std::floor((Lt - dend[d]) / D + 0.5);
            const int kg = ng - n0;
            hp[cle][kg] += 1.0;
            gr_p[tr[i]][kg] += 1.0;
            gr_p[NI][kg] += 1.0;
            kp[cle].add(kg);
            ralp[cle] += F[d].dL > 0.0 ? 1.0 : 0.0;
            ral_t_p[tr[i]] += F[d].dL > 0.0 ? 1.0 : 0.0;
            ph_p[ip].add(Lt - ng * D);
            // sans phase
            const size_t d2 = don[Ud(rng)];
            const int nn = (int)std::floor((Lt - dend[d2]) / D + 0.5);
            const int kn2 = nn - n0;
            hn[cle][kn2] += 1.0;
            gr_n[tr[i]][kn2] += 1.0;
            gr_n[NI][kn2] += 1.0;
            kn[cle].add(kn2);
            ph_n[ip].add(Lt - nn * D);
        }
    }

    // --- fichiers
    const std::string pc = dir + "/fin_test_classes.txt";
    FILE* fc = std::fopen(pc.c_str(), "w");
    if (!fc) throw std::runtime_error("impossible d'ecrire " + pc);
    std::fprintf(fc, "# etape 8 : tirage de n ; k = n - arrondi(L / pas), L = distance vertex - fin mediane du Z ; cibles "
                     "paires, donneurs impairs ; %d tirages par cible\n", NT);
    std::fprintf(fc, "# colonnes : Z dz region tranche N_cibles k_moy_reel k_et_reel k_moy_phase k_et_phase k_moy_sans "
                     "k_et_sans chi2ndf_phase ndf_phase chi2ndf_sans ndf_sans frac_rallonges_reel frac_rallonges_phase\n");
    std::vector<double> c2p, c2n;
    for (std::map<long, double>::const_iterator it = nr8.begin(); it != nr8.end(); ++it) {
        const long cle = it->first;
        const int Z = (int)(cle / 100), cl = (int)(cle % 100);
        const double Nr = it->second, Ng = Nr * NT;
        int dfp = 0, dfn = 0;
        const double cp = chi2_8(hr[cle], hp[cle], Nr, Ng, dfp);
        const double cn = chi2_8(hr[cle], hn[cle], Nr, Ng, dfn);
        if (cp == cp) c2p.push_back(cp);
        if (cn == cn) c2n.push_back(cn);
        std::fprintf(fc, "%d %d %d %d %ld %.4f %.4f %.4f %.4f %.4f %.4f %.3f %d %.3f %d %.4f %.4f\n", Z, G[Z].dz, cl / NI,
                     cl % NI, (long)Nr, kr[cle].moy(), kr[cle].et(), kp[cle].moy(), kp[cle].et(), kn[cle].moy(),
                     kn[cle].et(), cp, dfp, cn, dfn, ralr[cle] / Nr, ralp[cle] / Ng);
    }
    std::fclose(fc);

    const std::string pk = dir + "/fin_test_k.txt";
    FILE* fk = std::fopen(pk.c_str(), "w");
    if (!fk) throw std::runtime_error("impossible d'ecrire " + pk);
    std::fprintf(fk, "# etape 8 : distribution de k (fractions) ; colonnes : k, puis pour tous puis chaque tranche : reel phase sans\n");
    for (int k = -6; k <= 6; ++k) {
        std::fprintf(fk, "%d", k);
        for (int q = 0; q <= NI; ++q) {
            const int t = (q == 0) ? NI : q - 1;
            double Sr = 0, Sp = 0, Sn = 0;
            for (std::map<int, double>::const_iterator it = gr_r[t].begin(); it != gr_r[t].end(); ++it) Sr += it->second;
            for (std::map<int, double>::const_iterator it = gr_p[t].begin(); it != gr_p[t].end(); ++it) Sp += it->second;
            for (std::map<int, double>::const_iterator it = gr_n[t].begin(); it != gr_n[t].end(); ++it) Sn += it->second;
            std::fprintf(fk, " %.5f %.5f %.5f", gr_r[t].count(k) ? gr_r[t][k] / Sr : 0.0,
                         gr_p[t].count(k) ? gr_p[t][k] / Sp : 0.0, gr_n[t].count(k) ? gr_n[t][k] / Sn : 0.0);
        }
        std::fprintf(fk, "\n");
    }
    std::fclose(fk);

    const std::string pp = dir + "/fin_test_phase.txt";
    FILE* fp = std::fopen(pp.c_str(), "w");
    if (!fp) throw std::runtime_error("impossible d'ecrire " + pp);
    std::fprintf(fp, "# etape 8 : dend (mm) par tranche de phase de la cible ; colonnes : phase_centre N moy_reel et_reel "
                     "moy_phase et_phase moy_sans et_sans\n");
    for (int p = 0; p < NP; ++p)
        std::fprintf(fp, "%.2f %ld %.4f %.4f %.4f %.4f %.4f %.4f\n", (p + 0.5) / NP, (long)ph_r[p].n, ph_r[p].moy(),
                     ph_r[p].et(), ph_p[p].moy(), ph_p[p].et(), ph_n[p].moy(), ph_n[p].et());
    std::fclose(fp);

    // --- console
    std::printf("[fin-test] cibles %ld (paires), %d tirages chacune ; fenetre de phase moyenne %.3f (elargissements %ld) ; "
                "KE/A hors des bornes du groupe %ld\n", n_cibles, NT, n_cibles ? s_fen / n_cibles : 0.0, n_elargi, n_hors);
    const char* nm[3] = {"reel ", "phase", "sans "};
    for (int q = 0; q <= NI; ++q) {
        const int t = (q == 0) ? NI : q - 1;
        char lab[32];
        if (t == NI) std::snprintf(lab, sizeof(lab), "toutes");
        else std::snprintf(lab, sizeof(lab), "%.0f-%.0f", ei[t], ei[t + 1]);
        const std::map<int, double>* h[3] = {&gr_r[t], &gr_p[t], &gr_n[t]};
        for (int s = 0; s < 3; ++s) {
            double S = 0, m = 0, m2 = 0;
            for (std::map<int, double>::const_iterator it = h[s]->begin(); it != h[s]->end(); ++it) {
                S += it->second; m += it->first * it->second; m2 += it->first * it->first * it->second;
            }
            m /= S;
            const double sd = std::sqrt(std::max(0.0, m2 / S - m * m));
            std::printf("[fin-test] incl %-6s %s : k moyen %+.4f, ecart-type %.4f ; fractions k=-2..+2 :", lab, nm[s], m, sd);
            for (int k = -2; k <= 2; ++k) std::printf(" %.4f", h[s]->count(k) ? h[s]->find(k)->second / S : 0.0);
            std::printf("\n");
        }
        if (t < NI)
            std::printf("[fin-test] incl %-6s rallonges : reel %.4f, phase %.4f\n", lab, ral_t_r[t] / n_t[t],
                        ral_t_p[t] / (n_t[t] * NT));
    }
    std::sort(c2p.begin(), c2p.end());
    std::sort(c2n.begin(), c2n.end());
    std::printf("[fin-test] chi2/ndf par classe (k reel contre k tire) : phase : %ld classes, mediane %.3f, 90 %% %.3f, "
                "max %.3f ; sans phase : mediane %.3f, 90 %% %.3f, max %.3f\n", (long)c2p.size(), quant7(c2p, 0.5),
                quant7(c2p, 0.9), c2p.empty() ? NAN : c2p.back(), quant7(c2n, 0.5), quant7(c2n, 0.9),
                c2n.empty() ? NAN : c2n.back());
    std::printf("[fin-test] dend par phase (moyenne / ecart-type, mm) : reel | phase | sans\n");
    for (int p = 0; p < NP; ++p)
        std::printf("  phase %.1f-%.1f : %+.3f / %.3f | %+.3f / %.3f | %+.3f / %.3f\n", (double)p / NP, (p + 1.0) / NP,
                    ph_r[p].moy(), ph_r[p].et(), ph_p[p].moy(), ph_p[p].et(), ph_n[p].moy(), ph_n[p].et());
    std::printf("[fin-test] fichiers : %s, %s, %s\n", pc.c_str(), pk.c_str(), pp.c_str());
}

// ===========================================================================
// tirage de la fin pour le generateur complet (etape 5, cible_complete = 1) -- voir etude_fin.hpp
// ===========================================================================

void TirageFin::construit(const std::vector<EtudeFrag>& F, double delta_cm, const EtudeParams& par)
{
    delta = delta_cm;
    pas = 10.0 * delta;
    NI = (int)par.incl_bornes.size() - 1;
    phase = par.fin_phase;
    k_min = par.fin_k_min;
    ei = par.incl_bornes;
    std::map<int, std::vector<double> > xz;
    for (size_t i = 0; i < F.size(); ++i)
        if (!F[i].e.empty() && F[i].ev % 2 == 1) xz[F[i].Z].push_back(F[i].x[F[i].n - 1] - delta / F[i].A);
    med.clear();
    for (std::map<int, std::vector<double> >::iterator it = xz.begin(); it != xz.end(); ++it) {
        std::vector<double> v = it->second;
        std::sort(v.begin(), v.end());
        med[it->first] = v[v.size() / 2];
    }
    L.assign(F.size(), NAN);
    dend.assign(F.size(), NAN);
    tr.assign(F.size(), -1);
    std::map<int, std::vector<size_t> > donZ;
    for (size_t i = 0; i < F.size(); ++i) {
        const EtudeFrag& f = F[i];
        if (f.e.empty() || med.find(f.Z) == med.end()) continue;
        tr[i] = tranche7(ei, f.incl);
        L[i] = 10.0 * f.A * (f.x[0] - med[f.Z]);
        dend[i] = 10.0 * f.A * (f.x[f.n - 1] - delta / f.A - med[f.Z]);
        if (tr[i] >= 0 && f.ev % 2 == 1) donZ[f.Z].push_back(i);
    }
    groupes.clear();
    for (std::map<int, std::vector<size_t> >::const_iterator iz = donZ.begin(); iz != donZ.end(); ++iz) {
        const int Z = iz->first;
        Groupe gr;
        gr.bornes.assign(NR + 1, 0.0);
        std::vector<size_t> g;
        for (size_t l = 0; l < par.fin_dz_liste.size(); ++l) {
            gr.dz = (int)par.fin_dz_liste[l];
            g.clear();
            for (int z = Z - gr.dz; z <= Z + gr.dz; ++z) {
                std::map<int, std::vector<size_t> >::const_iterator it = donZ.find(z);
                if (it != donZ.end()) g.insert(g.end(), it->second.begin(), it->second.end());
            }
            std::vector<double> k(g.size());
            for (size_t r = 0; r < g.size(); ++r) k[r] = F[g[r]].keA;
            std::sort(k.begin(), k.end());
            gr.bornes[0] = k.front();
            gr.bornes[NR] = k.back();
            for (int r = 1; r < NR; ++r) gr.bornes[r] = quant7(k, (double)r / NR);
            std::vector<long> cnt(NR * NI, 0);
            for (size_t r = 0; r < g.size(); ++r) {
                if (F[g[r]].dL > 0.0) continue;
                ++cnt[region(gr, F[g[r]].keA) * NI + tr[g[r]]];
            }
            long cmin = cnt[0];
            for (size_t c = 1; c < cnt.size(); ++c) if (cnt[c] < cmin) cmin = cnt[c];
            if (cmin >= par.fin_n_min) break;
        }
        gr.cl.assign(NR * NI, std::vector<size_t>());
        for (size_t r = 0; r < g.size(); ++r) gr.cl[region(gr, F[g[r]].keA) * NI + tr[g[r]]].push_back(g[r]);
        groupes[Z] = gr;
    }
}

int TirageFin::region(const Groupe& gr, double keA) const
{
    int ir = 0;
    while (ir < NR - 1 && keA >= gr.bornes[ir + 1]) ++ir;
    return ir;
}

long TirageFin::tire(const std::vector<EtudeFrag>& F, size_t i, std::mt19937& rng, int& n_gen, double& dend_gen) const
{
    const EtudeFrag& f = F[i];
    std::map<int, Groupe>::const_iterator ig = groupes.find(f.Z);
    std::map<int, double>::const_iterator im = med.find(f.Z);
    const int t = tranche7(ei, f.incl);
    if (ig == groupes.end() || im == med.end() || t < 0) return -1;
    const std::vector<size_t>& don = ig->second.cl[region(ig->second, f.keA) * NI + t];
    if (don.empty()) return -1;
    const double Lt = 10.0 * f.A * (f.x[0] - im->second);
    const double phi = frac8(Lt / pas);
    double w = phase;
    std::vector<size_t> cand;
    for (;;) {
        cand.clear();
        for (size_t r = 0; r < don.size(); ++r)
            if (dphase8(frac8(dend[don[r]] / pas), phi) <= w) cand.push_back(don[r]);
        if ((int)cand.size() >= k_min || w >= 0.5) break;
        w *= 2.0;
    }
    if (cand.empty()) cand = don;
    std::uniform_int_distribution<size_t> U(0, cand.size() - 1);
    const size_t d = cand[U(rng)];
    n_gen = (int)std::floor((Lt - dend[d]) / pas + 0.5);
    dend_gen = Lt - n_gen * pas;
    return (long)d;
}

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

// ===========================================================================
// etape 10 : dependance du residu des noeuds de fin et du vertex a KE/A et a la position de fin -- voir etude_fin.hpp
// ===========================================================================

// moindres carres y = a + b u + c v (u, v centres) ; renvoie b, c, leurs erreurs, l'ecart-type residuel ; b1, sb1 :
// pente en u seul
struct Reg10 {
    double n, su, sv, sy, suu, svv, suv, suy, svy, syy;
    Reg10() : n(0), su(0), sv(0), sy(0), suu(0), svv(0), suv(0), suy(0), svy(0), syy(0) {}
    void add(double u, double v, double y)
    {
        n += 1; su += u; sv += v; sy += y; suu += u * u; svv += v * v; suv += u * v; suy += u * y; svy += v * y; syy += y * y;
    }
    void calc(double& moy, double& b, double& sb, double& c, double& sc, double& sres, double& b1, double& sb1) const
    {
        moy = b = sb = c = sc = sres = b1 = sb1 = NAN;
        if (n < 20) return;
        const double mu = su / n, mv = sv / n, my = sy / n;
        const double Cuu = suu / n - mu * mu, Cvv = svv / n - mv * mv, Cuv = suv / n - mu * mv;
        const double Cuy = suy / n - mu * my, Cvy = svy / n - mv * my, Cyy = syy / n - my * my;
        moy = my;
        const double det = Cuu * Cvv - Cuv * Cuv;
        if (Cuu > 0.0) {
            b1 = Cuy / Cuu;
            const double r1 = Cyy - b1 * Cuy;
            sb1 = std::sqrt(std::max(0.0, r1) / ((n - 2) * Cuu));
        }
        if (!(det > 0.0)) return;
        b = (Cvv * Cuy - Cuv * Cvy) / det;
        c = (Cuu * Cvy - Cuv * Cuy) / det;
        const double vr = std::max(0.0, Cyy - b * Cuy - c * Cvy);
        sres = std::sqrt(vr * n / (n - 3));
        sb = sres * std::sqrt(Cvv / (det * n));
        sc = sres * std::sqrt(Cuu / (det * n));
    }
};

void etude_fin10(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                 const std::string& dir)
{
    const std::vector<double>& ei = par.incl_bornes;
    const int NI = (int)ei.size() - 1;
    const int KF = 11, KV = par.extrap_m0;              // noeuds de fin k = 0..10 ; noeuds du vertex m < V
    std::vector<std::vector<double> > ep;
    std::vector<char> ok;
    residu_norm_corps(F, M, par, ep, ok);
    // fin mediane par Z (tous les fragments) et position de fin dend (mm)
    std::map<int, std::vector<double> > xz;
    for (size_t i = 0; i < F.size(); ++i)
        if (ok[i]) xz[F[i].Z].push_back(F[i].x[F[i].n - 1] - delta / F[i].A);
    std::map<int, double> med;
    for (std::map<int, std::vector<double> >::iterator it = xz.begin(); it != xz.end(); ++it) {
        std::vector<double> v = it->second;
        std::sort(v.begin(), v.end());
        med[it->first] = v[v.size() / 2];
    }
    std::map<int, std::vector<size_t> > parZ;
    for (size_t i = 0; i < F.size(); ++i)
        if (ok[i] && tranche7(ei, F[i].incl) >= 0 && F[i].n >= KF + KV) parZ[F[i].Z].push_back(i);
    const std::string pr = dir + "/regressions.txt";
    FILE* fr = std::fopen(pr.c_str(), "w");
    if (!fr) throw std::runtime_error("impossible d'ecrire " + pr);
    std::fprintf(fr, "# etape 10 : residu normalise corps z' = a + b (KE/A - moyenne) + c (dend - moyenne), par Z (groupe Z +- 2) "
                     "et tranche (-1 : toutes) ; zone 0 = fin (k depuis le dernier noeud), 1 = vertex (m depuis le vertex)\n");
    std::fprintf(fr, "# colonnes : Z tranche zone k N moyenne b(par MeV/u) sb c(par mm) sc ecart_type_residuel b_seul sb_seul "
                     "keA_moy keA_et\n");
    // resume : pour chaque (zone, k), pentes de tous les Z (toutes tranches)
    std::vector<std::vector<double> > Bf(KF), Cf(KF), Bv(KV), Cv(KV), Tf(KF), Tv(KV);
    for (std::map<int, std::vector<size_t> >::const_iterator iz = parZ.begin(); iz != parZ.end(); ++iz) {
        const int Z = iz->first;
        std::vector<size_t> g;
        for (int z = Z - 2; z <= Z + 2; ++z) {
            std::map<int, std::vector<size_t> >::const_iterator it = parZ.find(z);
            if (it != parZ.end()) g.insert(g.end(), it->second.begin(), it->second.end());
        }
        if (g.size() < 200) continue;
        double km = 0, k2 = 0;
        for (size_t r = 0; r < g.size(); ++r) { km += F[g[r]].keA; k2 += F[g[r]].keA * F[g[r]].keA; }
        km /= g.size();
        const double ket = std::sqrt(std::max(0.0, k2 / g.size() - km * km));
        for (int t = -1; t < NI; ++t) {
            std::vector<Reg10> rf(KF), rv(KV);
            for (size_t r = 0; r < g.size(); ++r) {
                const EtudeFrag& f = F[g[r]];
                if (t >= 0 && tranche7(ei, f.incl) != t) continue;
                const double u = f.keA;
                const double v = 10.0 * f.A * (f.x[f.n - 1] - delta / f.A - med[f.Z]);
                const std::vector<double>& e = ep[g[r]];
                for (int k = 0; k < KF; ++k) rf[k].add(u, v, e[f.n - 1 - k]);
                for (int m = 0; m < KV; ++m) rv[m].add(u, v, e[m]);
            }
            for (int zone = 0; zone < 2; ++zone) {
                const int NK = zone ? KV : KF;
                for (int k = 0; k < NK; ++k) {
                    const Reg10& R = zone ? rv[k] : rf[k];
                    double mo, b, sb, c, sc, sr, b1, sb1;
                    R.calc(mo, b, sb, c, sc, sr, b1, sb1);
                    std::fprintf(fr, "%d %d %d %d %ld %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", Z, t, zone, k,
                                 (long)R.n, mo, b, sb, c, sc, sr, b1, sb1, km, ket);
                    if (t == -1 && b == b) {
                        if (zone) { Bv[k].push_back(b); Cv[k].push_back(c); Tv[k].push_back(b / sb); }
                        else { Bf[k].push_back(b); Cf[k].push_back(c); Tf[k].push_back(b / sb); }
                    }
                }
            }
        }
    }
    std::fclose(fr);
    std::printf("[pentes] residu normalise corps, groupes Z +- 2, toutes tranches : mediane sur les Z de la pente en KE/A "
                "(effet de 0.1 MeV/u) et en position de fin (effet de 1 mm) ; fraction des Z ou |pente KE/A| > 3 sigma\n");
    for (int zone = 0; zone < 2; ++zone) {
        const int NK = zone ? KV : KF;
        for (int k = 0; k < NK; ++k) {
            std::vector<double> b = zone ? Bv[k] : Bf[k], c = zone ? Cv[k] : Cf[k], tt = zone ? Tv[k] : Tf[k];
            std::sort(b.begin(), b.end());
            std::sort(c.begin(), c.end());
            long ns = 0;
            for (size_t i = 0; i < tt.size(); ++i) if (std::fabs(tt[i]) > 3.0) ++ns;
            std::printf("  %s %2d : KE/A %+.3f [%+.3f, %+.3f]   fin %+.3f [%+.3f, %+.3f]   significatif %ld / %ld\n",
                        zone ? "vertex+" : "fin-   ", k, 0.1 * quant7(b, 0.5), 0.1 * quant7(b, 0.1), 0.1 * quant7(b, 0.9),
                        quant7(c, 0.5), quant7(c, 0.1), quant7(c, 0.9), ns, (long)tt.size());
        }
    }
    std::printf("[pentes] fichier : %s (crochets : 10 %% et 90 %% des Z)\n", pr.c_str());
}
