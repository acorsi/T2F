// complete_tables.cpp : voir complete_tables.hpp
#include "complete_tables.hpp"
#include "profiles.hpp"
#include "table_local.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

bool is_nan(double v) { return !(v == v); }

// ------------------------------------------------------------------ lecture d'une table
struct Tab {
    int Z;
    std::map<std::string, double> hd;           // paires cle = nombre de l'en-tete (la derniere l'emporte)
    std::map<std::string, double> reco, gen;    // lignes mesure_reco et mesure_generee
    std::map<std::string, double> fvr, fvg;     // format 4 : lignes fin_vertex_reco et fin_vertex_generee
    std::vector<double> rho_reco, rho_in;       // rho mesure reco, rho_entree
    std::vector<double> x, n, q, s;             // colonnes
    std::vector<std::string> lines;             // fichier brut (copie des tables gardees)
};

double get(const std::map<std::string, double>& m, const std::string& k, double def = NaN)
{
    std::map<std::string, double>::const_iterator it = m.find(k);
    return (it == m.end()) ? def : it->second;
}

bool to_double(const std::string& t, double& v)
{
    if (t.empty()) return false;
    char* end = 0;
    v = std::strtod(t.c_str(), &end);
    return end != t.c_str() && *end == '\0';
}

std::vector<std::string> split_ws(const std::string& s)
{
    std::vector<std::string> out;
    std::istringstream in(s);
    std::string t;
    while (in >> t) out.push_back(t);
    return out;
}

// paires "cle = nombre" ; les caracteres non alphanumeriques en tete de cle sont retires ("(n_fit" -> "n_fit")
void parse_pairs(const std::string& body, std::map<std::string, double>& m)
{
    std::vector<std::string> t = split_ws(body);
    for (size_t i = 0; i + 2 < t.size(); ++i) {
        if (t[i + 1] != "=") continue;
        double v;
        if (!to_double(t[i + 2], v)) continue;
        std::string k = t[i];
        size_t a = 0;
        while (a < k.size() && !(std::isalnum((unsigned char)k[a]) || k[a] == '_')) ++a;
        k = k.substr(a);
        if (!k.empty()) m[k] = v;
    }
}

// nombres qui suivent "key =" sur la ligne
std::vector<double> numbers_after(const std::string& body, const std::string& key)
{
    std::vector<double> out;
    std::vector<std::string> t = split_ws(body);
    for (size_t i = 0; i + 1 < t.size(); ++i) {
        if (t[i] != key || t[i + 1] != "=") continue;
        for (size_t j = i + 2; j < t.size(); ++j) {
            double v;
            if (!to_double(t[j], v)) break;
            out.push_back(v);
        }
        break;
    }
    return out;
}

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }

bool read_table(const std::string& path, Tab& T)
{
    std::ifstream in(path.c_str());
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        T.lines.push_back(line);
        if (!line.empty() && line[0] == '#') {
            std::string body = line.substr(1);
            size_t a = body.find_first_not_of(" \t");
            body = (a == std::string::npos) ? std::string() : body.substr(a);
            if (starts_with(body, "mesure_reco")) {
                parse_pairs(body, T.reco);
                T.rho_reco = numbers_after(body, "rho");
            } else if (starts_with(body, "mesure_generee")) {
                parse_pairs(body, T.gen);
            } else if (starts_with(body, "fin_vertex_reco")) {
                parse_pairs(body, T.fvr);
            } else if (starts_with(body, "fin_vertex_generee")) {
                parse_pairs(body, T.fvg);
            } else if (starts_with(body, "rho_entree =")) {
                T.rho_in = numbers_after(body, "rho_entree");
            } else if (starts_with(body, "rho_filtre =") || starts_with(body, "h =")) {
                // recalcules a la synthese
            } else {
                parse_pairs(body, T.hd);
            }
            continue;
        }
        std::vector<std::string> t = split_ws(line);
        if (t.size() < 4) continue;
        double v[4];
        bool ok = true;
        for (int k = 0; k < 4; ++k) ok = ok && to_double(t[k], v[k]);
        if (!ok) continue;
        T.x.push_back(v[0]); T.n.push_back(v[1]); T.q.push_back(v[2]); T.s.push_back(v[3]);
    }
    T.Z = (int)get(T.hd, "Z", -1);
    const int fmt = (int)get(T.hd, "format", 0);
    return (fmt == 3 || fmt == 4) && T.Z > 0 && T.x.size() >= 2;
}

// ------------------------------------------------------------------ outils numeriques
double median(std::vector<double> v)
{
    if (v.empty()) return NaN;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// moindres carres ponderes, polynome de degre deg (<= 2) ; false si le systeme est singulier
bool poly_fit(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& w, int deg,
              std::vector<double>& c)
{
    const int m = deg + 1;
    double A[3][4] = {{0}};
    for (size_t i = 0; i < x.size(); ++i) {
        double p[3] = {1.0, x[i], x[i] * x[i]};
        for (int a = 0; a < m; ++a) {
            for (int b = 0; b < m; ++b) A[a][b] += w[i] * p[a] * p[b];
            A[a][m] += w[i] * p[a] * y[i];
        }
    }
    for (int col = 0; col < m; ++col) {              // Gauss avec pivot partiel
        int piv = col;
        for (int r = col + 1; r < m; ++r)
            if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
        if (!(std::fabs(A[piv][col]) > 1.0e-300)) return false;
        for (int k = 0; k <= m; ++k) std::swap(A[col][k], A[piv][k]);
        for (int r = 0; r < m; ++r) {
            if (r == col) continue;
            const double f = A[r][col] / A[col][col];
            for (int k = col; k <= m; ++k) A[r][k] -= f * A[col][k];
        }
    }
    c.assign(3, 0.0);
    for (int a = 0; a < m; ++a) c[a] = A[a][m] / A[a][a];
    return true;
}

double poly_eval(const std::vector<double>& c, double x) { return c[0] + c[1] * x + c[2] * x * x; }

// valeur au point Z a partir des valeurs aux Z gardes (Zk croissants) : interpolation lineaire entre les deux Z
// gardes qui encadrent Z ; au-dela, droite ajustee sur les n_bord Z gardes les plus proches (constante s'il n'y
// en a qu'un). Les valeurs NaN sont ignorees.
// log_z = true : interpolation et extrapolation lineaires en log Z (loi de puissance pour log alpha).
// extrap = false : au-dela des Z gardes, valeur du Z garde le plus proche (grandeurs trop bruitees pour une droite).
double value_at(int Z, const std::vector<int>& Zk, const std::vector<double>& v, int n_bord, bool log_z = false,
                bool extrap = true)
{
    std::vector<double> zz, vv;
    for (size_t i = 0; i < Zk.size(); ++i)
        if (!is_nan(v[i])) { zz.push_back(log_z ? std::log((double)Zk[i]) : (double)Zk[i]); vv.push_back(v[i]); }
    const size_t n = zz.size();
    if (n == 0) return NaN;
    if (n == 1) return vv[0];
    const double zt = log_z ? std::log((double)Z) : (double)Z;
    if (zt >= zz[0] && zt <= zz[n - 1]) {
        size_t j = 1;
        while (j < n - 1 && zz[j] < zt) ++j;
        const double f = (zt - zz[j - 1]) / (zz[j] - zz[j - 1]);
        return vv[j - 1] + f * (vv[j] - vv[j - 1]);
    }
    if (!extrap) return (zt < zz[0]) ? vv[0] : vv[n - 1];
    std::vector<double> fx, fy, fw;
    const size_t nb = ((size_t)n_bord < n) ? (size_t)n_bord : n;
    if (zt < zz[0]) for (size_t i = 0; i < nb; ++i) { fx.push_back(zz[i]); fy.push_back(vv[i]); }
    else            for (size_t i = n - nb; i < n; ++i) { fx.push_back(zz[i]); fy.push_back(vv[i]); }
    fw.assign(fx.size(), 1.0);
    std::vector<double> c;
    if (fx.size() < 2 || !poly_fit(fx, fy, fw, 1, c)) return (zt < zz[0]) ? vv[0] : vv[n - 1];
    return poly_eval(c, zt);
}

// valeur d'une table en x : 0 avant le debut (cote fin de trace), NaN apres la fin (cote vertex)
double table_val(const std::vector<double>& x, const std::vector<double>& y, double xv)
{
    if (xv < x[0]) return 0.0;
    if (xv > x.back()) return NaN;
    return interp_at(x, y, x.size(), xv);
}

// zone mesuree d'une table : n > 0 et q >= frac x max(q mesure)
std::vector<size_t> measured_zone(const Tab& T, double frac)
{
    double qm = 0.0;
    for (size_t i = 0; i < T.x.size(); ++i)
        if (T.n[i] > 0 && T.q[i] > qm) qm = T.q[i];
    std::vector<size_t> idx;
    for (size_t i = 0; i < T.x.size(); ++i)
        if (T.n[i] > 0 && T.q[i] >= frac * qm && qm > 0.0) idx.push_back(i);
    return idx;
}

double max_measured_q(const Tab& T)
{
    double qm = 0.0;
    for (size_t i = 0; i < T.x.size(); ++i)
        if (T.n[i] > 0 && T.q[i] > qm) qm = T.q[i];
    return qm;
}

// somme des carres q_A(x) - q_B(x / s) / s sur la zone mesuree de A (points ou B est defini) ; npt : points utilises
double homothety_cost(const Tab& A, const Tab& B, const std::vector<size_t>& idx, double s, long& npt)
{
    double f = 0.0;
    npt = 0;
    for (size_t k = 0; k < idx.size(); ++k) {
        const size_t i = idx[k];
        const double qb = table_val(B.x, B.q, A.x[i] / s);
        if (is_nan(qb)) continue;
        const double e = A.q[i] - qb / s;
        f += e * e;
        ++npt;
    }
    return f;
}

// facteur s qui superpose au mieux q_B transforme sur q_A (balayage en log de 0.6 a 1.6, puis parabole) ;
// rms : ecart rms correspondant / max(q_A mesure)
double fit_homothety(const Tab& A, const Tab& B, double& rms)
{
    const std::vector<size_t> idx = measured_zone(A, 0.02);
    const int NS = 2000;
    const double l0 = std::log(0.6), l1 = std::log(1.6), dl = (l1 - l0) / NS;
    std::vector<double> F(NS + 1);
    std::vector<long> P(NS + 1);
    int kb = -1;
    for (int k = 0; k <= NS; ++k) {
        long np = 0;
        F[k] = homothety_cost(A, B, idx, std::exp(l0 + k * dl), np);
        P[k] = np;
        if (np < 5) { F[k] = NaN; continue; }
        F[k] /= (double)np;
        if (kb < 0 || F[k] < F[kb]) kb = k;
    }
    if (kb < 0) { rms = NaN; return NaN; }
    double lb = l0 + kb * dl;
    if (kb > 0 && kb < NS && !is_nan(F[kb - 1]) && !is_nan(F[kb + 1])) {
        const double den = F[kb - 1] - 2.0 * F[kb] + F[kb + 1];
        if (den > 0.0) lb += 0.5 * dl * (F[kb - 1] - F[kb + 1]) / den;
    }
    const double s = std::exp(lb);
    long np = 0;
    const double f = homothety_cost(A, B, idx, s, np);
    const double qm = max_measured_q(A);
    rms = (np > 0 && qm > 0.0) ? std::sqrt(f / np) / qm : NaN;
    return s;
}

// support : q mis a 0 avant le dernier zero qui precede le maximum ; sigma = 0 la ou q = 0
void clean_support_local(std::vector<double>& q, std::vector<double>& s)
{
    const size_t n = q.size();
    if (n == 0) return;
    size_t jm = 0;
    for (size_t j = 1; j < n; ++j)
        if (q[j] > q[jm]) jm = j;
    size_t j = jm;
    while (j > 0 && q[j] > 0.0) --j;
    if (q[j] <= 0.0)
        for (size_t k = 0; k <= j; ++k) q[k] = 0.0;
    for (size_t k = 0; k < n; ++k)
        if (!(q[k] > 0.0)) { q[k] = 0.0; s[k] = 0.0; }
}

bool contains(const std::vector<int>& v, int z) { return std::find(v.begin(), v.end(), z) != v.end(); }

// ------------------------------------------------------------------ diagnostic
struct Diag {
    long N;
    bool exists;
    bool fail_a, fail_b, fail_c;
    std::string reasons;
    double sq_bulk, rho[5], d_reco, g_reco;     // rho[1..4]
    double forme, forme_seuil;
    double vtx_ecart;                           // format 4 : plus grand |genere / reco - 1| des dispersions du vertex
    bool keep;
};

void add_reason(Diag& d, const std::string& r)
{
    if (!d.reasons.empty()) d.reasons += ",";
    d.reasons += r;
}


// bruit statistique de q_moy, au carre, relatif a max(q_moy) : moyenne sur la zone mesuree de var(x) / n(x), avec
// var(x) = sigma_loc^2 + (g_sigma q_moy)^2 + (pente de q_moy x sigma du decalage)^2 (dispersion d'un profil autour de
// q_moy) et n(x) le nombre de profils au point x. Approximation (correlations entre noeuds ignorees).
double shape_noise2(const Tab& T)
{
    const std::vector<size_t> idx = measured_zone(T, 0.02);
    const double qm = max_measured_q(T);
    const double gs = get(T.reco, "g_sigma", 0.0), ds = get(T.reco, "delta_sigma_mm", 0.0);
    const double am = get(T.hd, "A_moy", 0.0);
    const double dsx = (am > 0.0) ? ds / (10.0 * am) : 0.0;     // sigma du decalage en cm/u
    double sum = 0.0;
    long np = 0;
    for (size_t k = 0; k < idx.size(); ++k) {
        const size_t i = idx[k];
        if (!(T.n[i] > 0.0)) continue;
        double slope = 0.0;
        if (i > 0 && i + 1 < T.x.size() && T.x[i + 1] > T.x[i - 1])
            slope = (T.q[i + 1] - T.q[i - 1]) / (T.x[i + 1] - T.x[i - 1]);
        const double v = T.s[i] * T.s[i] + gs * gs * T.q[i] * T.q[i] + slope * slope * dsx * dsx;
        sum += v / T.n[i];
        ++np;
    }
    return (np > 0 && qm > 0.0) ? sum / np / (qm * qm) : 0.0;
}

// ecart de forme du candidat i : q_moy contre la prediction des voisins non signales les plus proches de chaque
// cote, transformes par l'homothetie ajustee ; rms / max(q_moy) sur la zone mesuree ; stat : bruit statistique
// attendu de cet ecart (meme unite)
double shape_residual(std::map<int, Tab>& tabs, const std::vector<int>& cand, const std::vector<char>& bad, size_t i,
                      double& stat)
{
    stat = NaN;
    const int z = cand[i];
    int zl = -1, zu = -1;
    for (size_t j = 0; j < cand.size(); ++j) {
        if (j == i || bad[j]) continue;
        if (cand[j] < z) zl = cand[j];
        if (cand[j] > z && zu < 0) zu = cand[j];
    }
    const Tab& A = tabs[z];
    std::vector<int> nb;
    std::vector<double> w;
    if (zl > 0 && zu > 0) { nb.push_back(zl); w.push_back((double)(zu - z)); nb.push_back(zu); w.push_back((double)(z - zl)); }
    else if (zl > 0) { nb.push_back(zl); w.push_back(1.0); }
    else if (zu > 0) { nb.push_back(zu); w.push_back(1.0); }
    if (nb.empty()) return NaN;
    std::vector<double> sj(nb.size());
    for (size_t k = 0; k < nb.size(); ++k) {
        double r;
        sj[k] = fit_homothety(A, tabs[nb[k]], r);
        if (is_nan(sj[k])) return NaN;
    }
    const std::vector<size_t> idx = measured_zone(A, 0.02);
    double se = 0.0;
    long np = 0;
    for (size_t k = 0; k < idx.size(); ++k) {
        const size_t ii = idx[k];
        double p = 0.0, ww = 0.0;
        bool av = true;
        for (size_t m = 0; m < nb.size(); ++m) {
            const double qb = table_val(tabs[nb[m]].x, tabs[nb[m]].q, A.x[ii] / sj[m]);
            if (is_nan(qb)) { av = false; break; }
            p += w[m] * qb / sj[m];
            ww += w[m];
        }
        if (!av || !(ww > 0.0)) continue;
        const double e = A.q[ii] - p / ww;
        se += e * e;
        ++np;
    }
    const double qm = max_measured_q(A);
    if (!(np > 0 && qm > 0.0)) return NaN;
    // bruit statistique attendu de cet ecart : celui de q_moy de A plus celui de la prediction (poids normalises)
    double ww = 0.0;
    for (size_t m = 0; m < nb.size(); ++m) ww += w[m];
    double v2 = shape_noise2(A);
    for (size_t m = 0; m < nb.size(); ++m) v2 += (w[m] / ww) * (w[m] / ww) * shape_noise2(tabs[nb[m]]);
    stat = std::sqrt(v2);
    return std::sqrt(se / np) / qm;
}

// tendance de sigma_loc / q_moy (corps de la trace) en Z, sur les Z gardes, ponderee par n_profils :
//   Z dans l'intervalle des Z gardes : polynome de degre 2 ajuste sur tous les Z gardes ;
//   au-dela : droite ajustee sur les n_bord Z gardes du bord le plus proche.
// cote = -1 (bord bas), +1 (bord haut), 0 (interieur) : choisit l'ajustement, pour evaluer le Z cible et ses voisins
// avec la meme courbe.
double sq_trend(double Z, int cote, const std::vector<int>& kept, const std::vector<double>& sq,
                const std::vector<double>& N, int n_bord)
{
    std::vector<double> fx, fy, fw;
    if (cote == 0) {
        for (size_t i = 0; i < kept.size(); ++i)
            if (!is_nan(sq[i])) { fx.push_back(kept[i]); fy.push_back(sq[i]); fw.push_back(N[i]); }
    } else {
        std::vector<size_t> ok;
        for (size_t i = 0; i < kept.size(); ++i) if (!is_nan(sq[i])) ok.push_back(i);
        const size_t nb = ((size_t)n_bord < ok.size()) ? (size_t)n_bord : ok.size();
        for (size_t k = 0; k < nb; ++k) {
            const size_t i = (cote < 0) ? ok[k] : ok[ok.size() - 1 - k];
            fx.push_back(kept[i]); fy.push_back(sq[i]); fw.push_back(N[i]);
        }
    }
    std::vector<double> c;
    const int deg = (cote == 0) ? 2 : 1;
    if ((int)fx.size() <= deg || !poly_fit(fx, fy, fw, deg, c)) return NaN;
    return poly_eval(c, Z);
}

// ------------------------------------------------------------------ ecriture
void write_kept(const std::string& path, const Tab& T)
{
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("impossible d'ecrire " + path);
    for (size_t i = 0; i < T.lines.size(); ++i) {
        std::fprintf(f, "%s\n", T.lines[i].c_str());
        if (i == 0) std::fprintf(f, "# origine = mesure   (table de build_table, gardee par complete_tables)\n");
    }
    std::fclose(f);
}

} // namespace

// ---------------------------------------------------------------------------
void run_complete_tables(const CompleteParams& par)
{
    std::printf("\n=== complete_tables ===\n");
    std::printf("  tables lues dans %s, ecrites dans %s, Z = %d a %d\n", par.input_dir.c_str(), par.output_dir.c_str(),
                par.Z_table_min, par.Z_table_max);
    std::printf("  n_bon = %d ; seuils : rms_q %g, rms_sigma %g, rel_delta %g, rel_g %g, noeuds %g, gain_delta %g ; "
                "k_mad = %g, seuil_forme = %g, k_forme = %g, seuil_rel_vertex = %g, n_bord = %d\n", par.n_bon, par.seuil_rms_q,
                par.seuil_rms_sigma, par.seuil_rel_delta, par.seuil_rel_g, par.seuil_noeuds, par.seuil_gain_delta, par.k_mad,
                par.seuil_forme, par.k_forme, par.seuil_rel_vertex, par.n_bord);

    // --- lecture : toutes les tables profil_Z<Z>.dat de Z = 1 a 120
    std::map<int, Tab> tabs;
    for (int z = 1; z <= 120; ++z) {
        char path[2048];
        std::snprintf(path, sizeof(path), "%s/profil_Z%d.dat", par.input_dir.c_str(), z);
        Tab T;
        std::ifstream probe(path);
        if (!probe) continue;
        probe.close();
        if (!read_table(path, T)) {
            std::printf("  ATTENTION : %s illisible ou pas au format 3 ou 4, ignoree\n", path);
            continue;
        }
        if (T.Z != z) {
            std::printf("  ATTENTION : %s contient Z = %d, ignoree\n", path, T.Z);
            continue;
        }
        tabs[z] = T;
    }
    if (tabs.size() < 2) throw std::runtime_error("complete_tables : moins de 2 tables lisibles dans " + par.input_dir);
    std::printf("  %ld table(s) lue(s)\n", (long)tabs.size());

    // --- diagnostic a) et b)
    std::map<int, Diag> D;
    for (std::map<int, Tab>::const_iterator it = tabs.begin(); it != tabs.end(); ++it) {
        const Tab& T = it->second;
        Diag d;
        d.exists = true;
        d.N = (long)get(T.hd, "n_profils", 0);
        d.fail_a = d.fail_b = d.fail_c = false;
        d.forme = NaN;
        d.forme_seuil = NaN;
        d.vtx_ecart = NaN;
        d.keep = false;
        if (d.N < par.n_bon) { d.fail_a = true; add_reason(d, "n<n_bon"); }
        if (get(T.hd, "calibration_impossible", 0) > 0.5) { d.fail_b = true; add_reason(d, "calibration_impossible"); }
        const double rq = get(T.hd, "fermeture_rms_q_moy"), rs = get(T.hd, "fermeture_rms_sigma_loc");
        if (!(rq <= par.seuil_rms_q)) { d.fail_b = true; add_reason(d, "fermeture_q"); }
        if (!(rs <= par.seuil_rms_sigma)) { d.fail_b = true; add_reason(d, "fermeture_sigma"); }
        const double dr = get(T.reco, "delta_sigma_mm"), dg = get(T.gen, "delta_sigma_mm");
        const double gr = get(T.reco, "g_sigma"), gg = get(T.gen, "g_sigma");
        if (!(dr > 0.0 && std::fabs(dg / dr - 1.0) <= par.seuil_rel_delta)) { d.fail_b = true; add_reason(d, "delta_gen/reco"); }
        if (!(gr > 0.0 && std::fabs(gg / gr - 1.0) <= par.seuil_rel_g)) { d.fail_b = true; add_reason(d, "g_gen/reco"); }
        const double nr = get(T.hd, "reco_noeuds_par_profil"), ng = get(T.hd, "generee_noeuds_par_profil");
        if (!(std::fabs(ng - nr) <= par.seuil_noeuds)) { d.fail_b = true; add_reason(d, "noeuds"); }
        const double gd = get(T.hd, "gain_delta");
        if (gd > par.seuil_gain_delta) { d.fail_b = true; add_reason(d, "gain_delta"); }
        // format 4 : dispersions du vertex (q0/m, q1/m, q2/m, q1/q2, q0/moy5), generees contre reco
        if (!T.fvr.empty() || !T.fvg.empty()) {
            const char* kv[5] = {"sigma_q0_m", "sigma_q1_m", "sigma_q2_m", "sigma_q1_q2", "sigma_q0_moy5"};
            double emax = 0.0;
            for (int k = 0; k < 5; ++k) {
                const double vr = get(T.fvr, kv[k]), vg = get(T.fvg, kv[k]);
                const double e = (vr > 0.0 && vg > 0.0) ? std::fabs(vg / vr - 1.0) : 1.0e9;
                if (e > emax) emax = e;
            }
            d.vtx_ecart = emax;
            if (!(emax <= par.seuil_rel_vertex)) { d.fail_b = true; add_reason(d, "vertex"); }
        }
        // grandeurs pour c)
        std::vector<double> r;
        const std::vector<size_t> body = measured_zone(T, 0.5);
        for (size_t k = 0; k < body.size(); ++k) r.push_back(T.s[body[k]] / T.q[body[k]]);
        d.sq_bulk = median(r);
        for (int k = 1; k <= 4; ++k) d.rho[k] = (T.rho_reco.size() >= (size_t)k) ? T.rho_reco[k - 1] : NaN;
        d.rho[0] = NaN;
        d.d_reco = dr;
        d.g_reco = gr;
        D[it->first] = d;
    }

    // --- diagnostic c) : coherence en Z, sur les Z qui passent a et b
    std::vector<int> cand;
    for (std::map<int, Diag>::const_iterator it = D.begin(); it != D.end(); ++it)
        if (!it->second.fail_a && !it->second.fail_b) cand.push_back(it->first);
    const int NF = 7;
    const char* fname[NF] = {"sigma_sur_q", "rho1", "rho2", "rho3", "rho4", "delta_reco", "g_reco"};
    std::map<int, std::vector<double> > resid_norm;             // residu / (echelle x f_N), par grandeur
    // tolerance elargie pour les Z peu peuples : f_N = max(1, racine(N_median / N)) (fluctuation statistique)
    double N_med = 0.0;
    {
        std::vector<double> nn;
        for (size_t i = 0; i < cand.size(); ++i) nn.push_back((double)D[cand[i]].N);
        N_med = median(nn);
    }
    for (int fi = 0; fi < NF; ++fi) {
        std::vector<int> zs;
        std::vector<double> ys, ws;
        for (size_t i = 0; i < cand.size(); ++i) {
            const Diag& d = D[cand[i]];
            double v = (fi == 0) ? d.sq_bulk : (fi <= 4) ? d.rho[fi] : (fi == 5) ? d.d_reco : d.g_reco;
            if (is_nan(v)) continue;
            zs.push_back(cand[i]); ys.push_back(v); ws.push_back((double)d.N);
        }
        if (zs.size() < 6) continue;
        std::vector<char> out(zs.size(), 0);
        std::vector<double> res(zs.size(), 0.0);
        double scale = 0.0;
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<double> fx, fy, fw;
            for (size_t i = 0; i < zs.size(); ++i)
                if (!out[i]) { fx.push_back(zs[i]); fy.push_back(ys[i]); fw.push_back(ws[i]); }
            std::vector<double> c;
            if (fx.size() < 4 || !poly_fit(fx, fy, fw, 2, c)) break;
            std::vector<double> ar;
            for (size_t i = 0; i < zs.size(); ++i) {
                const double fN = std::max(1.0, std::sqrt(N_med / ws[i]));
                res[i] = (ys[i] - poly_eval(c, zs[i])) / fN;
                if (!out[i]) ar.push_back(std::fabs(res[i]));
            }
            scale = 1.4826 * median(ar);
            if (!(scale > 0.0)) break;
            for (size_t i = 0; i < zs.size(); ++i) out[i] = (std::fabs(res[i]) > par.k_mad * scale) ? 1 : 0;
        }
        if (!(scale > 0.0)) continue;
        for (size_t i = 0; i < zs.size(); ++i) {
            std::vector<double>& rn = resid_norm[zs[i]];
            if (rn.empty()) rn.assign(NF, NaN);
            rn[fi] = res[i] / scale;
            if (std::fabs(res[i]) > par.k_mad * scale) {
                D[zs[i]].fail_c = true;
                add_reason(D[zs[i]], std::string("hors_tendance_") + fname[fi]);
            }
        }
    }
    // forme : q_moy contre la prediction des voisins (Z les plus proches de chaque cote, parmi les candidats non
    // signales) par homothetie. Seuil : racine(seuil_forme^2 + (k_forme x bruit statistique attendu)^2), le bruit
    // statistique venant du nombre de profils de Z et de ses voisins. Iteratif : le Z le plus ecarte (rapport au
    // seuil) est signale, puis les formes sont recalculees sans lui (un Z anormal fausserait ses voisins).
    {
        std::vector<char> bad(cand.size(), 0);
        for (size_t i = 0; i < cand.size(); ++i) bad[i] = D[cand[i]].fail_c ? 1 : 0;
        for (int iter = 0; iter < (int)cand.size(); ++iter) {
            int worst = -1;
            double worst_r = 0.0;
            for (size_t i = 0; i < cand.size(); ++i) {
                if (bad[i]) continue;
                double st;
                const double fo = shape_residual(tabs, cand, bad, i, st);
                const double th = is_nan(st) ? par.seuil_forme
                                             : std::sqrt(par.seuil_forme * par.seuil_forme + par.k_forme * par.k_forme * st * st);
                D[cand[i]].forme = fo;
                D[cand[i]].forme_seuil = th;
                if (fo > th && fo / th > worst_r) { worst = (int)i; worst_r = fo / th; }
            }
            if (worst < 0) break;
            bad[worst] = 1;
            D[cand[worst]].fail_c = true;
            add_reason(D[cand[worst]], "forme");
        }
    }
    // decision
    std::vector<int> kept;
    for (std::map<int, Diag>::iterator it = D.begin(); it != D.end(); ++it) {
        Diag& d = it->second;
        d.keep = !(d.fail_a || d.fail_b || d.fail_c);
        if (contains(par.Z_garder, it->first)) { d.keep = true; add_reason(d, "force_garder"); }
        if (contains(par.Z_remplacer, it->first)) { d.keep = false; add_reason(d, "force_remplacer"); }
        if (d.keep) kept.push_back(it->first);
    }
    if (kept.size() < 2) throw std::runtime_error("complete_tables : moins de 2 Z gardes, synthese impossible");

    // --- chaine des facteurs d'echelle entre Z gardes voisins : log alpha
    std::vector<double> la(kept.size(), 0.0), s_link(kept.size(), NaN), rms_link(kept.size(), NaN);
    for (size_t i = 1; i < kept.size(); ++i) {
        double r;
        const double s = fit_homothety(tabs[kept[i]], tabs[kept[i - 1]], r);
        if (is_nan(s)) throw std::runtime_error("complete_tables : ajustement d'homothetie impossible entre Z gardes voisins");
        s_link[i] = s;
        rms_link[i] = r;
        la[i] = la[i - 1] + std::log(s);
    }

    make_dir(par.output_dir);

    // --- diagnostic.txt
    {
        const std::string path = par.output_dir + "/diagnostic.txt";
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) throw std::runtime_error("impossible d'ecrire " + path);
        std::fprintf(f, "# complete_tables : diagnostic des tables de %s\n", par.input_dir.c_str());
        std::fprintf(f, "# n_bon = %d ; seuils : rms_q %g, rms_sigma %g, rel_delta %g, rel_g %g, noeuds %g, gain_delta %g ; "
                        "k_mad = %g ; seuil_forme = %g ; k_forme = %g ; seuil_rel_vertex = %g\n", par.n_bon, par.seuil_rms_q,
                     par.seuil_rms_sigma, par.seuil_rel_delta, par.seuil_rel_g, par.seuil_noeuds, par.seuil_gain_delta, par.k_mad,
                     par.seuil_forme, par.k_forme, par.seuil_rel_vertex);
        std::fprintf(f, "# decision : garde (table mesuree copiee) ou remplace (table synthetisee par homothetie)\n");
        std::fprintf(f, "# r_* : residu a la tendance en Z / echelle robuste (signale au-dela de k_mad) ; forme : ecart rms de q_moy a\n");
        std::fprintf(f, "#   la prediction des voisins / max(q_moy) ; seuil_f : seuil de forme de ce Z = racine(seuil_forme^2 + (k_forme x\n");
        std::fprintf(f, "#   bruit statistique attendu)^2) ; s_lien : facteur d'homothetie avec le Z garde precedent ; vtx : plus grand\n");
        std::fprintf(f, "#   |genere / reco - 1| des dispersions du vertex (q0/m, q1/m, q2/m, q1/q2, q0/moy5 ; format 4, sinon nan)\n");
        std::fprintf(f, "# colonnes : Z  n_profils  decision  sigma_sur_q  rho1  rho2  rho3  rho4  delta_reco  g_reco  "
                        "r_sq  r_rho1  r_rho2  r_rho3  r_rho4  r_delta  r_g  forme  seuil_f  s_lien  vtx  raisons\n");
        for (std::map<int, Diag>::const_iterator it = D.begin(); it != D.end(); ++it) {
            const Diag& d = it->second;
            std::vector<double> rn = resid_norm.count(it->first) ? resid_norm[it->first] : std::vector<double>(NF, NaN);
            double sl = NaN;
            for (size_t i = 0; i < kept.size(); ++i) if (kept[i] == it->first) sl = s_link[i];
            std::fprintf(f, "%3d %7ld %-8s %.4f %.4f %.4f %.4f %.4f %.4f %.5f", it->first, d.N, d.keep ? "garde" : "remplace",
                         d.sq_bulk, d.rho[1], d.rho[2], d.rho[3], d.rho[4], d.d_reco, d.g_reco);
            for (int k = 0; k < NF; ++k) std::fprintf(f, " %6.2f", rn[k]);
            std::fprintf(f, " %.4f %.4f %.5f %.4f %s\n", d.forme, d.forme_seuil, sl, d.vtx_ecart,
                         d.reasons.empty() ? "-" : d.reasons.c_str());
        }
        std::fclose(f);
    }

    // --- grandeurs aux Z gardes, pour l'interpolation en Z
    std::vector<double> v_sq, v_N;
    for (size_t i = 0; i < kept.size(); ++i) { v_sq.push_back(D[kept[i]].sq_bulk); v_N.push_back((double)D[kept[i]].N); }
    std::vector<double> v_A, v_kmin, v_kmax, v_sd, v_sg, v_gm, v_cdg;
    for (size_t i = 0; i < kept.size(); ++i) {
        const Tab& T = tabs[kept[i]];
        v_A.push_back(get(T.hd, "A_moy"));
        v_kmin.push_back(get(T.hd, "KEsurA_min"));
        v_kmax.push_back(get(T.hd, "KEsurA_max"));
        v_sd.push_back(get(T.hd, "delta_sigma_mm"));
        v_sg.push_back(get(T.hd, "g_sigma"));
        v_gm.push_back(get(T.hd, "g_moyenne"));
        v_cdg.push_back(get(T.hd, "corr_delta_g"));
    }
    // format 4 : si toutes les tables gardees le sont, les tables synthetisees aussi (facteur vertex et dispersion
    // de la fin interpoles en Z, ligne commun recopiee)
    bool fmt4 = true;
    for (size_t i = 0; i < kept.size(); ++i)
        if ((int)get(tabs[kept[i]].hd, "format", 0) != 4) fmt4 = false;
    std::vector<double> v_vtx[3], v_dv[3], v_se, v_ka, v_lam;
    std::string commun_line;
    if (fmt4) {
        for (size_t i = 0; i < kept.size(); ++i) {
            // facteurs par noeud ; table ancienne a facteur unique : ce facteur pour les trois noeuds
            const double v1 = get(tabs[kept[i]].hd, "vertex_facteur_variance", 1.0);
            v_vtx[0].push_back(get(tabs[kept[i]].hd, "vertex_facteur_variance_0", v1));
            v_vtx[1].push_back(get(tabs[kept[i]].hd, "vertex_facteur_variance_1", v1));
            v_vtx[2].push_back(get(tabs[kept[i]].hd, "vertex_facteur_variance_2", v1));
            v_dv[0].push_back(get(tabs[kept[i]].hd, "vertex_corr_ecart_01", 0.0));
            v_dv[1].push_back(get(tabs[kept[i]].hd, "vertex_corr_ecart_12", 0.0));
            v_dv[2].push_back(get(tabs[kept[i]].hd, "vertex_corr_ecart_02", 0.0));
            v_se.push_back(get(tabs[kept[i]].hd, "sigma_fin_extra_mm", 0.0));
            v_ka.push_back(get(tabs[kept[i]].hd, "seuil_coupe_facteur", 1.0));
            v_lam.push_back(get(tabs[kept[i]].hd, "pente_fin_mm", 1.0));
        }
        const std::vector<std::string>& ln = tabs[kept[0]].lines;
        for (size_t i = 0; i < ln.size(); ++i)
            if (ln[i].compare(0, 11, "# commun = ") == 0) { commun_line = ln[i]; break; }
    }
    const Tab& T0 = tabs[kept[0]];
    const double W = get(T0.hd, "W"), delta = get(T0.hd, "delta"), eps_ref = get(T0.hd, "eps_ref");
    const double Q_ref = get(T0.hd, "Q_ref"), x_max_fac = get(T0.hd, "x_max_fac", 1.2);
    const int n_fit = (int)get(T0.hd, "n_fit", 10);

    // --- tables de sortie
    int n_copy = 0, n_syn = 0;
    for (int z = par.Z_table_min; z <= par.Z_table_max; ++z) {
        char path[2048];
        std::snprintf(path, sizeof(path), "%s/profil_Z%d.dat", par.output_dir.c_str(), z);
        if (D.count(z) && D[z].keep) {
            write_kept(path, tabs[z]);
            ++n_copy;
            continue;
        }
        // voisins
        size_t il = kept.size(), iu = kept.size();
        for (size_t i = 0; i < kept.size(); ++i) {
            if (kept[i] < z) il = i;
            if (kept[i] > z && iu == kept.size()) iu = i;
        }
        std::vector<size_t> nb;
        std::vector<double> w;
        if (il < kept.size() && iu < kept.size()) {
            nb.push_back(il); w.push_back((double)(kept[iu] - z) / (double)(kept[iu] - kept[il]));
            nb.push_back(iu); w.push_back((double)(z - kept[il]) / (double)(kept[iu] - kept[il]));
        } else {
            nb.push_back(il < kept.size() ? il : iu);
            w.push_back(1.0);
        }
        const double la_z = value_at(z, kept, la, par.n_bord, true);
        std::vector<double> sj(nb.size());
        for (size_t k = 0; k < nb.size(); ++k) sj[k] = std::exp(la_z - la[nb[k]]);
        // sigma / q n'est pas invariant par homothetie : sigma_loc du voisin multiplie par le rapport de la tendance
        // de sigma / q en Z (cible / voisin), evaluee sur la meme courbe
        const int cote = (z < kept.front()) ? -1 : (z > kept.back()) ? 1 : 0;
        std::vector<double> rsq(nb.size(), 1.0);
        {
            const double tz = sq_trend(z, cote, kept, v_sq, v_N, par.n_bord);
            for (size_t k = 0; k < nb.size(); ++k) {
                const double tv = sq_trend(kept[nb[k]], cote, kept, v_sq, v_N, par.n_bord);
                if (tz > 0.0 && tv > 0.0) rsq[k] = tz / tv;
                if (rsq[k] < 0.67) rsq[k] = 0.67;               // garde-fou contre une droite extrapolee trop loin
                if (rsq[k] > 1.5) rsq[k] = 1.5;
            }
        }

        // grille : pas delta / A_moy(Z), du debut le plus a gauche des voisins transformes
        const double A_z = value_at(z, kept, v_A, par.n_bord);
        const double dx = delta / A_z;
        double xs = 1.0e300, xe_av = 1.0e300;                   // debut ; fin de la zone ou tous les voisins sont definis
        for (size_t k = 0; k < nb.size(); ++k) {
            const Tab& V = tabs[kept[nb[k]]];
            xs = std::min(xs, sj[k] * V.x.front());
            xe_av = std::min(xe_av, sj[k] * V.x.back());
        }
        const long j0 = (long)std::floor(xs / dx);
        std::vector<double> X, Q, S;
        for (long j = j0; (double)j * dx <= xe_av + 1.0e-12; ++j) {
            const double xv = (double)j * dx;
            double qv = 0.0, sv = 0.0, ww = 0.0;
            for (size_t k = 0; k < nb.size(); ++k) {
                const Tab& V = tabs[kept[nb[k]]];
                const double qb = table_val(V.x, V.q, xv / sj[k]);
                const double sb = table_val(V.x, V.s, xv / sj[k]);
                if (is_nan(qb) || is_nan(sb)) continue;
                qv += w[k] * qb / sj[k];
                sv += w[k] * rsq[k] * sb / sj[k];
                ww += w[k];
            }
            if (!(ww > 0.0)) break;
            X.push_back(xv); Q.push_back(qv / ww); S.push_back(sv / ww);
        }
        if (X.size() < (size_t)(n_fit + 2)) {
            std::printf("[complete_tables] Z = %2d : grille trop courte, table non ecrite\n", z);
            continue;
        }
        clean_support_local(Q, S);
        // debut du support (cote fin de trace) : moyenne ponderee des debuts des voisins transformes (dernier zero
        // avant le premier point ou q_moy > 0, ou q_moy lineaire part de 0) ; sans cette coupure, la moyenne des
        // voisins aurait l'union de leurs supports
        {
            double xsup = 0.0, wsp = 0.0;
            for (size_t k = 0; k < nb.size(); ++k) {
                const Tab& V = tabs[kept[nb[k]]];
                for (size_t j = 1; j < V.x.size(); ++j)
                    if (V.q[j] > 0.0) { xsup += w[k] * sj[k] * V.x[j - 1]; wsp += w[k]; break; }
            }
            if (wsp > 0.0) {
                xsup /= wsp;
                for (size_t j = 0; j < X.size(); ++j)
                    if (X[j] <= xsup) { Q[j] = 0.0; S[j] = 0.0; }
            }
        }
        // etendue : la table doit couvrir KEsurA_max(Z) avec la marge x_max_fac, comme build_table
        // KE/A couvert : extrapole en Z, mais jamais plus etroit que celui du Z garde le plus proche (la table doit
        // couvrir les energies que la simulation demandera ; une energie au-dela de la table fausserait le profil)
        double kmax = value_at(z, kept, v_kmax, par.n_bord);
        double kmin = value_at(z, kept, v_kmin, par.n_bord);
        {
            const double kmax_n = value_at(z, kept, v_kmax, par.n_bord, false, false);
            const double kmin_n = value_at(z, kept, v_kmin, par.n_bord, false, false);
            if (!(kmax >= kmax_n)) kmax = kmax_n;
            if (!(kmin <= kmin_n)) kmin = kmin_n;
        }
        const double c_max = kmax * 1.0e6 / W;                  // e-/u
        {
            // prolongement lineaire (n_fit derniers points), sigma constant, jusqu'a couvrir c_max puis x_max_fac
            std::vector<double> fx(X.end() - n_fit, X.end()), fy(Q.end() - n_fit, Q.end()), fw(n_fit, 1.0), c;
            double s_end = 0.0;
            for (int k = 0; k < n_fit; ++k) s_end += S[S.size() - 1 - k];
            s_end /= n_fit;
            const bool lin = poly_fit(fx, fy, fw, 1, c);
            std::vector<double> I;
            cumulative(X, Q, I);
            double x_far = NaN;
            for (size_t j = 1; j < X.size(); ++j)
                if (I[j] >= c_max) { x_far = X[j]; break; }
            long guard = 0;
            while (is_nan(x_far) && guard < 100000) {
                const double xv = X.back() + dx;
                double qv = lin ? poly_eval(c, xv) : Q.back();
                if (qv < 0.0) qv = 0.0;
                I.push_back(I.back() + 0.5 * (qv + Q.back()) * dx);
                X.push_back(xv); Q.push_back(qv); S.push_back(s_end);
                if (I.back() >= c_max) x_far = xv;
                ++guard;
            }
            const double x_max = x_max_fac * x_far;
            while (X.back() < x_max - 0.5 * dx) {
                const double xv = X.back() + dx;
                double qv = lin ? poly_eval(c, xv) : Q.back();
                if (qv < 0.0) qv = 0.0;
                X.push_back(xv); Q.push_back(qv); S.push_back(s_end);
            }
            while (X.size() > 2 && X.back() > x_max + 0.5 * dx) { X.pop_back(); Q.pop_back(); S.pop_back(); }
        }
        // parametres
        double x_fin = 0.0, wsum = 0.0;
        std::vector<double> rho;
        for (size_t k = 0; k < nb.size(); ++k) {
            const Tab& V = tabs[kept[nb[k]]];
            x_fin += w[k] * sj[k] * get(V.hd, "x_fin");
            wsum += w[k];
            if (rho.empty()) rho.assign(V.rho_in.size(), 0.0);
            for (size_t l = 0; l < rho.size() && l < V.rho_in.size(); ++l) rho[l] += w[k] * V.rho_in[l];
        }
        x_fin /= wsum;
        for (size_t l = 0; l < rho.size(); ++l) rho[l] /= wsum;
        double sd = value_at(z, kept, v_sd, par.n_bord, false, false);
        double sg = value_at(z, kept, v_sg, par.n_bord, false, false);
        double gm = value_at(z, kept, v_gm, par.n_bord, false, false);
        double cdg = value_at(z, kept, v_cdg, par.n_bord, false, false);
        if (!(sd > 0.0)) sd = 0.0;
        if (!(sg > 0.0)) sg = 0.0;
        if (cdg > 0.99) cdg = 0.99;
        if (cdg < -0.99) cdg = -0.99;
        if (is_nan(cdg)) cdg = 0.0;
        const int L = (int)rho.size();
        std::vector<double> rr(L + 1, 1.0), h, rho_h;
        for (int k = 1; k <= L; ++k) rr[k] = rho[k - 1];
        design_filter(rr, 2 * L, h, rho_h);

        // ecriture
        FILE* f = std::fopen(path, "w");
        if (!f) throw std::runtime_error(std::string("impossible d'ecrire ") + path);
        std::fprintf(f, "# table_profil  format = %d   modele = local\n", fmt4 ? 4 : 3);
        std::fprintf(f, "# origine = synthese   (complete_tables : homothetie des tables voisines gardees)\n");
        if (fmt4 && !commun_line.empty()) std::fprintf(f, "%s\n", commun_line.c_str());
        if (D.count(z))
            std::fprintf(f, "# remplace la table mesuree de %s (n_profils = %ld ; raisons : %s)\n", par.input_dir.c_str(),
                         D[z].N, D[z].reasons.c_str());
        else
            std::fprintf(f, "# pas de table mesuree pour ce Z dans %s\n", par.input_dir.c_str());
        std::fprintf(f, "# Z = %d\n", z);
        std::fprintf(f, "# n_profils = 0   (table synthetisee)\n");
        std::fprintf(f, "# voisins :");
        for (size_t k = 0; k < nb.size(); ++k)
            std::fprintf(f, " Z %d (poids %.4f, s %.6f, rapport_sigma_sur_q %.4f)", kept[nb[k]], w[k], sj[k], rsq[k]);
        std::fprintf(f, "\n# homothetie : q(x) = q_voisin(x / s) / s , sigma_loc de meme, x_fin = s x_fin_voisin (conserve\n");
        std::fprintf(f, "#   l'integrale de q dx, donc l'energie par nucleon et l'ancrage) ; s = alpha(Z) / alpha(voisin)\n");
        std::fprintf(f, "#   sigma_loc est en plus multiplie par rapport_sigma_sur_q = tendance de sigma/q en Z (cible / voisin) :\n");
        std::fprintf(f, "#   degre 2 sur tous les Z gardes a l'interieur, droite sur les %d Z gardes du bord au-dela\n", par.n_bord);
        std::fprintf(f, "# extrapolation_en_Z = %d   (1 : Z hors de l'intervalle des Z gardes, %d a %d)\n",
                     (z < kept.front() || z > kept.back()) ? 1 : 0, kept.front(), kept.back());
        std::fprintf(f, "# A_moy = %.3f   (interpole / extrapole en Z)\n", A_z);
        std::fprintf(f, "# KEsurA_min = %.5f   (MeV/u, interpole / extrapole en Z ; au-dela des Z gardes, intervalle jamais plus\n", kmin);
        std::fprintf(f, "#   etroit que celui du Z garde le plus proche)\n");
        std::fprintf(f, "# KEsurA_max = %.5f   (MeV/u)\n", kmax);
        std::fprintf(f, "# W = %g   (eV)\n", W);
        std::fprintf(f, "# eps_ref = %g   (MeV/u, energie apparente residuelle par nucleon au point d'ancrage)\n", eps_ref);
        std::fprintf(f, "# Q_ref = %.6g   (e-/u)\n", Q_ref);
        std::fprintf(f, "# delta = %.6g   (cm, pas des noeuds de la reco)\n", delta);
        std::fprintf(f, "# dx = %.6g   (cm/u, pas de la table = delta / A_moy)\n", dx);
        std::fprintf(f, "# x : r/A en cm/u, x = 0 au point d'ancrage, x > 0 vers le vertex, x < 0 vers la fin de trace\n");
        std::fprintf(f, "# x_max = %.6g   (fin de la table : x_max_fac = %g x point ou l'energie atteint KEsurA_max)\n",
                     X.back(), x_max_fac);
        std::fprintf(f, "# extrapolation : q_moy lineaire au-dela des voisins (n_fit = %d derniers points, borne a 0), sigma_loc constant\n", n_fit);
        std::fprintf(f, "# fin des profils generes :\n");
        std::fprintf(f, "# x_fin = %.7e   (cm/u)\n", x_fin);
        if (fmt4) {
            double vf[3], dv[3];
            for (int k = 0; k < 3; ++k) {
                vf[k] = value_at(z, kept, v_vtx[k], par.n_bord, false, false);
                if (!(vf[k] > 0.0)) vf[k] = 1.0;
                dv[k] = value_at(z, kept, v_dv[k], par.n_bord, false, false);
                if (is_nan(dv[k])) dv[k] = 0.0;
            }
            // borne des correlations du bloc vertex : celle du Z garde le plus proche (0.95 : tables anterieures)
            size_t kn = 0;
            for (size_t k = 1; k < kept.size(); ++k)
                if (std::abs(kept[k] - z) < std::abs(kept[kn] - z)) kn = k;
            const double vcm = get(tabs[kept[kn]].hd, "vertex_corr_max", 0.95);
            double se = value_at(z, kept, v_se, par.n_bord, false, false);
            double ka = value_at(z, kept, v_ka, par.n_bord, false, false);
            double la = value_at(z, kept, v_lam, par.n_bord, false, false);
            if (!(se >= 0.0)) se = 0.0;
            if (!(ka > 0.0)) ka = 1.0;
            if (!(la > 0.0)) la = 1.0;
            std::fprintf(f, "# seuil_coupe_facteur = %.5g   (interpole en Z entre Z gardes ; au-dela, Z garde le plus proche)\n", ka);
            std::fprintf(f, "# pente_fin_mm = %.5g   (idem)\n", la);
            std::fprintf(f, "# sigma_fin_extra_mm = %.5g   (idem)\n", se);
            std::fprintf(f, "# vertex_facteur_variance_0 = %.5g  vertex_facteur_variance_1 = %.5g  vertex_facteur_variance_2 = %.5g   (idem)\n",
                         vf[0], vf[1], vf[2]);
            std::fprintf(f, "# vertex_corr_ecart_01 = %.5g  vertex_corr_ecart_12 = %.5g  vertex_corr_ecart_02 = %.5g   (idem)\n",
                         dv[0], dv[1], dv[2]);
            std::fprintf(f, "# vertex_corr_max = %.5g   (recopie du Z garde le plus proche)\n", vcm);
        }
        std::fprintf(f, "# decalage de la chute et echelle : interpoles en Z entre Z gardes ; au-dela, valeurs du Z garde le plus proche\n");
        std::fprintf(f, "# delta_sigma_mm = %.5g   (parametre de generation)\n", sd);
        std::fprintf(f, "# g_moyenne = %.6g\n", gm);
        std::fprintf(f, "# g_sigma = %.5g   (parametre de generation)\n", sg);
        std::fprintf(f, "# corr_delta_g = %.4f   (parametre de generation)\n", cdg);
        std::fprintf(f, "# bruit local : rho_entree = moyenne ponderee des voisins\n");
        std::fprintf(f, "# rho_entree =");
        for (int k = 1; k <= L; ++k) std::fprintf(f, " %.5f", rr[k]);
        std::fprintf(f, "\n# rho_filtre =");
        for (int k = 1; k <= L && k < (int)rho_h.size(); ++k) std::fprintf(f, " %.5f", rho_h[k]);
        std::fprintf(f, "\n# n_h = %d   (filtre symetrique h_-%d .. h_%d, somme des h^2 = 1)\n", (int)h.size(), 2 * L, 2 * L);
        std::fprintf(f, "# h =");
        for (size_t j = 0; j < h.size(); ++j) std::fprintf(f, " %.7e", h[j] + 0.0);
        std::fprintf(f, "\n");
        std::fprintf(f, "# generation, aux noeuds m d'un fragment de masse A (noeud m en x_m, repere de la table) :\n");
        std::fprintf(f, "#   delta_mm, g : un tirage gaussien correle par profil (delta_sigma_mm, g_moyenne, g_sigma, corr_delta_g)\n");
        std::fprintf(f, "#   q_m = g q_moy(x_m - delta_mm / (10 A)) + sigma_loc(x_m) b_m ,  b_m = somme_k h_k w_(m-k) ,\n");
        std::fprintf(f, "#   w : un tirage N(0,1) independant par noeud ; valeurs negatives mises a 0 ; puis profil multiplie par\n");
        std::fprintf(f, "#   (KE / W) / integrale(profil), integrale = delta (q_0 / 2 + somme_(m >= 1) q_m) (e-)\n");
        std::fprintf(f, "#   depart x_d (noeud 0) : point ou l'integrale de g q_moy(x - delta_mm / (10 A)), depuis le debut de la table,\n");
        std::fprintf(f, "#   vaut KE / (A W) (e-/u) ; noeuds x_m = x_d - m delta / A tant que x_m - delta_mm / (10 A) > x_fin\n");
        if (fmt4)
            std::fprintf(f, "#   format 4 : plus la partie commune (fichier commun), comme les tables mesurees (voir leur en-tete)\n");
        std::fprintf(f, "#   implementation de reference : gen_from_table.py (et gen_profile dans table_local.cpp)\n");
        std::fprintf(f, "# KE d'entree de la generation : energie apparente mesuree (PHD et resolution a appliquer avant)\n");
        std::fprintf(f, "# colonnes : x  n  q_moy  sigma_loc   (n = 0 : table synthetisee)\n");
        for (size_t j = 0; j < X.size(); ++j)
            std::fprintf(f, "%.7e %6d %.7e %.7e\n", X[j], 0, Q[j], S[j]);
        std::fclose(f);
        ++n_syn;
        std::printf("[complete_tables] Z = %2d : synthese (%s) depuis", z,
                    D.count(z) ? ("remplace : " + D[z].reasons).c_str() : "absente");
        for (size_t k = 0; k < nb.size(); ++k) std::printf(" Z %d (s = %.4f, sigma/q x %.3f)", kept[nb[k]], sj[k], rsq[k]);
        std::printf("%s\n", (z < kept.front() || z > kept.back()) ? " [extrapolation en Z]" : "");
    }

    // resume
    std::printf("[complete_tables] Z gardes (%ld) :", (long)kept.size());
    for (size_t i = 0; i < kept.size(); ++i) std::printf(" %d", kept[i]);
    std::printf("\n[complete_tables] Z remplaces :");
    for (std::map<int, Diag>::const_iterator it = D.begin(); it != D.end(); ++it)
        if (!it->second.keep) std::printf(" %d (%s)", it->first, it->second.reasons.c_str());
    std::printf("\n[complete_tables] %d table(s) copiee(s), %d synthetisee(s) dans %s ; diagnostic : %s/diagnostic.txt\n",
                n_copy, n_syn, par.output_dir.c_str(), par.output_dir.c_str());
}
