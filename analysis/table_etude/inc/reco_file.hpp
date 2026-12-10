#pragma once

// ---------------------------------------------------------------------------
// RecoFile : lecture du fichier HDF5 de sortie de reco_profil (prod_refine.py / prod_io.py),
// via H5Reader (drift).
//
// Format lu (n evenements ; fragment 0 = demi-plan y > y_plane, fragment 1 = demi-plan y < y_plane) :
//   event_index, event_id (n)  ; vertex, u0, u1 (n,3) ; params (n,6) = x, z, a0, m0, a1, m1
//   chi2_start, chi2_geom, chi2_prof (n) ; n_iter (n)
//   L_base, dL, not_contained, tail_ratio, tail_sigma, n_nodes (n,2)
//   end_pos10, end_pos25, n_cut, n_grid, n_pos_cut (n,2) : troncature de fin ("prod_refine 3"), facultatifs ;
//     absents (fichiers plus anciens) : n_grid = n_nodes, n_cut = n_pos_cut = 0, end_pos10 = end_pos25 = NaN
//   frag_Z, frag_A, frag_KE_true, label_cos (n,2) : verite de simulation, facultatifs
//   prof_off (n+1), prof_val, prof_sig : noeuds du fragment 0 puis du fragment 1 de l'evenement e
//     dans [prof_off[e], prof_off[e+1]) ; noeud m a l = m * delta (cm) depuis le vertex.
//   prof_val, prof_sig en e-/cm.
// ---------------------------------------------------------------------------

#include <cstdint>
#include <string>
#include <vector>

struct FragProfile {
    int n;                      // nombre de noeuds sauves (apres troncature de fin)
    int n_grid;                 // noeuds de la grille ajustee (= n + n_cut)
    int n_cut, n_pos_cut;       // noeuds retires par la troncature ; parmi eux, noeuds > 0
    double end_pos10, end_pos25;   // position (cm, depuis le vertex) du passage sous 10 % (25 %) du maximum ; NaN sinon
    double L_base, dL;          // longueur avant rallonge, rallonge (cm)
    int not_contained;          // 1 = fin de profil non contenue apres rallonge
    double tail_ratio, tail_sigma;
    double u[3];                // direction unitaire (u0 ou u1)
    std::vector<double> l;      // abscisses m * delta (cm), du vertex vers la fin de trace
    std::vector<double> val;    // profil aux noeuds (e-/cm)
    std::vector<double> sig;    // ecart-type (non contraint)
    int Z, A;                   // verite ; -1 si absente
    double KE_true, label_cos;  // verite ; NaN si absente
};

struct RecoEvent {
    long long event_index, event_id;
    double vertex[3];
    double params[6];
    double chi2_start, chi2_geom, chi2_prof;
    int n_iter;
    FragProfile frag[2];        // 0 : y > y_plane ; 1 : y < y_plane
};

class RecoFile {
public:
    RecoFile();

    // lit tout le fichier en memoire et fait les controles de coherence ;
    // renvoie false (et remplit error()) en cas de probleme
    bool open(const std::string& path);
    const std::string& error() const { return err_; }

    long long n_events() const { return n_; }
    double delta() const { return delta_; }
    double y_plane() const { return y_plane_; }
    bool has_truth() const { return has_truth_; }   // au moins un frag_Z >= 0
    bool has_troncature() const { return has_tronc_; }   // colonnes de troncature presentes (n_grid, ...)
    const std::string& convention() const { return convention_; }
    const std::string& version() const { return version_; }
    const std::string& source() const { return source_; }

    // remplit ev avec l'evenement i (0 <= i < n_events())
    void get_event(long long i, RecoEvent& ev) const;

    // charge du profil (e-) : somme w_m val_m, w_0 = delta/2, w_m = delta ensuite
    double profile_integral(const FragProfile& p) const;

private:
    std::string err_;
    long long n_;
    double delta_, y_plane_;
    bool has_truth_, has_tronc_;
    std::string convention_, version_, source_;

    std::vector<int64_t> event_index_, event_id_, prof_off_;
    std::vector<double> vertex_, u0_, u1_, params_;
    std::vector<double> chi2_start_, chi2_geom_, chi2_prof_;
    std::vector<int32_t> n_iter_;
    std::vector<double> L_base_, dL_, tail_ratio_, tail_sigma_;
    std::vector<int32_t> not_contained_, n_nodes_;
    std::vector<int32_t> n_cut_, n_grid_, n_pos_cut_;
    std::vector<double> end_pos10_, end_pos25_;
    std::vector<int32_t> frag_Z_, frag_A_;
    std::vector<double> frag_KE_true_, label_cos_;
    std::vector<double> prof_val_, prof_sig_;
};
