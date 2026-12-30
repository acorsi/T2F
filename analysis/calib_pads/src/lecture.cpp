// Lecture des tranches de drift et du fichier de reco_profil. Aucune grandeur vraie n'est lue
// (ni /H, /L, /vertex, /P/pq, ni frag_Z, frag_A, frag_KE_true).
#include "lecture.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <algorithm>
#include <iostream>
#include <hdf5.h>

static hid_t ouvre(const std::string& nom)
{
    std::ifstream test(nom.c_str());
    if (!test) arret("fichier introuvable : " + nom);
    test.close();
    hid_t f = H5Fopen(nom.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) arret("ce n'est pas un fichier HDF5 lisible : " + nom);
    return f;
}

static hid_t ouvre_table(hid_t f, const char* nom)
{
    hid_t d = H5Dopen2(f, nom, H5P_DEFAULT);
    if (d < 0) arret(std::string("tableau absent : ") + nom);
    return d;
}

// Lit un tableau entier de nombres reels ; dim1 = nombre de colonnes attendu (1 ou 3)
static std::vector<double> lit_reels(hid_t f, const char* nom, int dim1)
{
    hid_t d = ouvre_table(f, nom);
    hid_t s = H5Dget_space(d);
    hsize_t dims[2] = {0, 1};
    int nd = H5Sget_simple_extent_ndims(s);
    if (nd < 1 || nd > 2) arret(std::string("dimensions inattendues : ") + nom);
    H5Sget_simple_extent_dims(s, dims, 0);
    if ((int)dims[1] != dim1) arret(std::string("nombre de colonnes inattendu : ") + nom);
    std::vector<double> v(dims[0] * dims[1]);
    if (H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &v[0]) < 0) arret(std::string("lecture impossible : ") + nom);
    H5Sclose(s);
    H5Dclose(d);
    return v;
}

static double attribut(hid_t f, const char* nom)
{
    hid_t a = H5Aopen_by_name(f, "/metadata", nom, H5P_DEFAULT, H5P_DEFAULT);
    if (a < 0) arret(std::string("attribut absent de /metadata : ") + nom);
    double x = 0;
    if (H5Aread(a, H5T_NATIVE_DOUBLE, &x) < 0) arret(std::string("attribut illisible : ") + nom);
    H5Aclose(a);
    return x;
}

// Reponse MINOS h(t) = (t/tau)^3 exp(-3t/tau) sin(t/tau), normalisee a 1 au maximum :
// aire = somme des echantillons (pas adc) pour 1 electron
static double aire_minos(double tau, double adc)
{
    double somme = 0, maxi = 0, dx = 1e-3;
    for (double x = 0.5 * dx; x < 30.0; x += dx) {
        double h = x * x * x * std::exp(-3 * x) * std::sin(x);
        somme += h * dx;
        if (h > maxi) maxi = h;
    }
    return somme / maxi * tau / adc;
}

static Detecteur lit_detecteur(hid_t f)
{
    Detecteur d;
    d.x = lit_reels(f, "/pads/x", 1);
    d.y = lit_reels(f, "/pads/y", 1);
    std::vector<double> id = lit_reels(f, "/pads/id", 1);
    for (size_t i = 0; i < id.size(); i++)
        if ((size_t)id[i] != i) arret("/pads/id n'est pas 0, 1, 2 ... : cas non prevu");
    if (attribut(f, "n_rings") != 0) arret("anode avec anneaux : cas non prevu (pads carres seulement)");
    d.demi = 0.5 * (attribut(f, "pad_size") + attribut(f, "inter_pad"));
    d.dkg = attribut(f, "dkg");
    d.dga = attribut(f, "dga");
    d.DT_kg = attribut(f, "DT_kg");
    d.DT_ga = attribut(f, "DT_ga");
    d.aire = aire_minos(attribut(f, "response_tau_ns"), attribut(f, "adc_period_ns"));
    return d;
}

static bool memes_conditions(const Detecteur& a, const Detecteur& b)
{
    return a.x == b.x && a.y == b.y && a.demi == b.demi && a.dkg == b.dkg && a.dga == b.dga
        && a.DT_kg == b.DT_kg && a.DT_ga == b.DT_ga && a.aire == b.aire;
}

Donnees lire_donnees(const Config& cfg)
{
    Donnees D;
    H5Eset_auto2(H5E_DEFAULT, 0, 0);      // les erreurs sont signalees par arret()

    // --- reconstruction ---
    hid_t fr = ouvre(cfg.reco_fichier);
    std::vector<double> rid = lit_reels(fr, "/event_id", 1);
    std::vector<double> rv = lit_reels(fr, "/vertex", 3);
    std::vector<double> ru0 = lit_reels(fr, "/u0", 3);
    std::vector<double> ru1 = lit_reels(fr, "/u1", 3);
    std::vector<double> rchi = lit_reels(fr, "/chi2_prof", 1);
    H5Fclose(fr);
    long idmax = -1;
    for (size_t i = 0; i < rid.size(); i++) if ((long)rid[i] > idmax) idmax = (long)rid[i];
    std::vector<long> ligne(idmax + 1, -1);     // ligne[event_id] = ligne dans le fichier de reconstruction
    for (size_t i = 0; i < rid.size(); i++) {
        if (ligne[(long)rid[i]] >= 0) arret("event_id en double dans le fichier de reconstruction");
        ligne[(long)rid[i]] = (long)i;
    }
    std::cout << "reconstruction : " << rid.size() << " evenements" << std::endl;

    // --- tranches de drift ---
    const double rad = std::acos(-1.0) / 180.0;
    const double uy_min = std::cos(cfg.theta_max * rad), uz_max = std::sin(cfg.incl_max * rad);
    long n_lus = 0, n_sans_reco = 0, n_coupes = 0;
    hid_t vint = H5Tvlen_create(H5T_NATIVE_INT), vflt = H5Tvlen_create(H5T_NATIVE_FLOAT);
    bool fini = false;
    for (int t = cfg.drift_premier; t <= cfg.drift_dernier && !fini; t++) {
        char num[16];
        std::snprintf(num, sizeof(num), "_%03d.h5", t);
        std::string nom = cfg.drift_prefixe + num;
        hid_t f = ouvre(nom);
        Detecteur det = lit_detecteur(f);
        if (D.det.x.empty()) D.det = det;
        else if (!memes_conditions(D.det, det)) arret("conditions differentes entre tranches : " + nom);
        std::vector<double> id = lit_reels(f, "/event_id", 1);
        hid_t dp = ouvre_table(f, "/P/pid"), dn = ouvre_table(f, "/P/pnt"), dq = ouvre_table(f, "/P/pqn");
        const hsize_t bloc = 2000;
        for (hsize_t i0 = 0; i0 < id.size() && !fini; i0 += bloc) {
            hsize_t nb = std::min(bloc, (hsize_t)id.size() - i0);
            std::vector<hvl_t> vp(nb), vn(nb), vq(nb);
            hid_t sm = H5Screate_simple(1, &nb, 0), sf = H5Dget_space(dp);
            H5Sselect_hyperslab(sf, H5S_SELECT_SET, &i0, 0, &nb, 0);
            if (H5Dread(dp, vint, sm, sf, H5P_DEFAULT, &vp[0]) < 0 || H5Dread(dn, vint, sm, sf, H5P_DEFAULT, &vn[0]) < 0
                || H5Dread(dq, vflt, sm, sf, H5P_DEFAULT, &vq[0]) < 0) arret("lecture impossible de /P dans " + nom);
            for (hsize_t i = 0; i < nb && !fini; i++) {
                n_lus++;
                long e = (long)id[i0 + i];
                long r = (e >= 0 && e <= idmax) ? ligne[e] : -1;
                if (r < 0) { n_sans_reco++; continue; }
                Evenement E;
                for (int k = 0; k < 3; k++) {
                    E.v[k] = (float)rv[3 * r + k];
                    E.u[0][k] = (float)ru0[3 * r + k];
                    E.u[1][k] = (float)ru1[3 * r + k];
                }
                bool ok = std::isfinite(rchi[r]) && rchi[r] < cfg.chi2_max && E.u[0][1] > uy_min && -E.u[1][1] > uy_min
                       && std::fabs(E.u[0][2]) < uz_max && std::fabs(E.u[1][2]) < uz_max;
                if (!ok) { n_coupes++; continue; }
                const int* p = (const int*)vp[i].p;
                const int* nt = (const int*)vn[i].p;
                const float* w = (const float*)vq[i].p;
                E.debut = (long)D.pid.size();
                E.n = (int)vp[i].len;
                size_t j = 0;
                for (int k = 0; k < E.n; k++) {
                    double s = 0;
                    if (j + nt[k] > vq[i].len) arret("/P/pnt et /P/pqn incoherents");
                    for (int m = 0; m < nt[k]; m++) s += w[j++];
                    if (p[k] < 0 || p[k] >= (int)D.det.x.size()) arret("identifiant de pad hors limites");
                    D.pid.push_back(p[k]);
                    D.q.push_back((float)(s / D.det.aire));
                }
                D.evt.push_back(E);
                if (cfg.n_max > 0 && (int)D.evt.size() >= cfg.n_max) fini = true;
            }
            H5Dvlen_reclaim(vint, sm, H5P_DEFAULT, &vp[0]);
            H5Dvlen_reclaim(vint, sm, H5P_DEFAULT, &vn[0]);
            H5Dvlen_reclaim(vflt, sm, H5P_DEFAULT, &vq[0]);
            H5Sclose(sm);
            H5Sclose(sf);
        }
        H5Dclose(dp);
        H5Dclose(dn);
        H5Dclose(dq);
        H5Fclose(f);
        std::cout << "lu : " << nom << std::endl;
    }
    H5Tclose(vint);
    H5Tclose(vflt);
    std::cout << "evenements lus " << n_lus << " ; sans reconstruction " << n_sans_reco << " ; coupes " << n_coupes
              << " ; gardes " << D.evt.size() << std::endl;
    std::cout << "somme des echantillons pour 1 electron : " << D.det.aire << std::endl;
    if (D.evt.empty()) arret("aucun evenement garde");
    return D;
}
