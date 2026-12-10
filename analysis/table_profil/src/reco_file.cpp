// reco_file.cpp : voir reco_file.hpp
#include "reco_file.hpp"
#include "h5reader.hpp"

#include <limits>
#include <sstream>
#include <stdexcept>

// ---------------------------------------------------------------------------
// lit le dataset 'name' (via H5Reader::read_array) et verifie sa forme :
//   ncols = 0 : dataset 1D de nrows elements ; ncols > 0 : dataset 2D (nrows, ncols)
//   nrows < 0 : nombre de lignes quelconque (renvoye dans nrows)
// leve std::runtime_error si la forme ne convient pas
// ---------------------------------------------------------------------------
template <class T>
static void read_checked(const H5Reader& r, const std::string& name, long long& nrows, int ncols,
                         std::vector<T>& out)
{
    std::vector<hsize_t> dims;
    out = r.read_array<T>("/" + name, dims);
    std::ostringstream msg;
    int rank_expected = (ncols == 0) ? 1 : 2;
    if ((int)dims.size() != rank_expected) {
        msg << "/" << name << " : " << dims.size() << " dimension(s), " << rank_expected << " attendue(s)";
        throw std::runtime_error(msg.str());
    }
    if (ncols > 0 && (int)dims[1] != ncols) {
        msg << "/" << name << " : " << dims[1] << " colonnes, " << ncols << " attendues";
        throw std::runtime_error(msg.str());
    }
    if (nrows >= 0 && (long long)dims[0] != nrows) {
        msg << "/" << name << " : " << dims[0] << " lignes, " << nrows << " attendues";
        throw std::runtime_error(msg.str());
    }
    nrows = (long long)dims[0];
}

// attribut chaine facultatif : "" si absent
static std::string attr_string_or_empty(const H5Reader& r, const std::string& name)
{
    try {
        return r.read_attribute_string("/", name);
    } catch (const std::exception&) {
        return "";
    }
}

// ---------------------------------------------------------------------------
RecoFile::RecoFile() : n_(0), delta_(0.0), y_plane_(0.0), has_truth_(false), has_tronc_(false) {}

bool RecoFile::open(const std::string& path)
{
    err_.clear();
    long long n = -1;
    long long nval = -1;
    try {
        H5Reader r(path);

        // --- attributs ---
        delta_ = r.read_attribute<double>("/", "delta");
        if (!(delta_ > 0.0)) throw std::runtime_error("attribut delta non positif");
        y_plane_ = r.read_attribute<double>("/", "y_plane");
        convention_ = attr_string_or_empty(r, "convention");
        version_ = attr_string_or_empty(r, "version");
        source_ = attr_string_or_empty(r, "source");

        // --- datasets par evenement (obligatoires) ---
        read_checked(r, "event_index", n, 0, event_index_);
        read_checked(r, "event_id", n, 0, event_id_);
        read_checked(r, "vertex", n, 3, vertex_);
        read_checked(r, "u0", n, 3, u0_);
        read_checked(r, "u1", n, 3, u1_);
        read_checked(r, "params", n, 6, params_);
        read_checked(r, "chi2_start", n, 0, chi2_start_);
        read_checked(r, "chi2_geom", n, 0, chi2_geom_);
        read_checked(r, "chi2_prof", n, 0, chi2_prof_);
        read_checked(r, "n_iter", n, 0, n_iter_);
        read_checked(r, "L_base", n, 2, L_base_);
        read_checked(r, "dL", n, 2, dL_);
        read_checked(r, "not_contained", n, 2, not_contained_);   // int8 dans le fichier
        read_checked(r, "tail_ratio", n, 2, tail_ratio_);
        read_checked(r, "tail_sigma", n, 2, tail_sigma_);
        read_checked(r, "n_nodes", n, 2, n_nodes_);

        const double nan = std::numeric_limits<double>::quiet_NaN();
        // --- troncature de fin ("prod_refine 3") : facultative, toutes les colonnes ou aucune ---
        const bool t_grid = r.exists("/n_grid"), t_cut = r.exists("/n_cut"), t_pos = r.exists("/n_pos_cut");
        const bool t_e10 = r.exists("/end_pos10"), t_e25 = r.exists("/end_pos25");
        has_tronc_ = t_grid && t_cut && t_pos && t_e10 && t_e25;
        if (!has_tronc_ && (t_grid || t_cut || t_pos || t_e10 || t_e25))
            throw std::runtime_error("colonnes de troncature incompletes (n_grid, n_cut, n_pos_cut, end_pos10, end_pos25)");
        if (has_tronc_) {
            read_checked(r, "n_grid", n, 2, n_grid_);
            read_checked(r, "n_cut", n, 2, n_cut_);
            read_checked(r, "n_pos_cut", n, 2, n_pos_cut_);
            read_checked(r, "end_pos10", n, 2, end_pos10_);
            read_checked(r, "end_pos25", n, 2, end_pos25_);
        } else {
            n_grid_ = n_nodes_;
            n_cut_.assign(2 * n, 0);
            n_pos_cut_.assign(2 * n, 0);
            end_pos10_.assign(2 * n, nan);
            end_pos25_.assign(2 * n, nan);
        }

        // --- verite (facultative : absente des donnees reelles) ---
        if (r.exists("/frag_Z")) read_checked(r, "frag_Z", n, 2, frag_Z_);
        else frag_Z_.assign(2 * n, -1);
        if (r.exists("/frag_A")) read_checked(r, "frag_A", n, 2, frag_A_);
        else frag_A_.assign(2 * n, -1);
        if (r.exists("/frag_KE_true")) read_checked(r, "frag_KE_true", n, 2, frag_KE_true_);
        else frag_KE_true_.assign(2 * n, nan);
        if (r.exists("/label_cos")) read_checked(r, "label_cos", n, 2, label_cos_);
        else label_cos_.assign(2 * n, nan);

        // --- profils ---
        long long noff = n + 1;
        read_checked(r, "prof_off", noff, 0, prof_off_);
        read_checked(r, "prof_val", nval, 0, prof_val_);
        read_checked(r, "prof_sig", nval, 0, prof_sig_);
    } catch (const std::exception& e) {
        err_ = path + " : " + e.what();
        return false;
    }
    n_ = n;

    // --- controles de coherence ---
    if (prof_off_[0] != 0 || prof_off_[n_] != nval) {
        std::ostringstream m;
        m << "prof_off incoherent : prof_off[0] = " << prof_off_[0] << ", prof_off[n] = " << prof_off_[n_]
          << ", taille de prof_val = " << nval;
        err_ = m.str();
        return false;
    }
    has_truth_ = false;
    for (long long i = 0; i < n_; ++i) {
        long long nb = prof_off_[i + 1] - prof_off_[i];
        int n0 = n_nodes_[2 * i], n1 = n_nodes_[2 * i + 1];
        if (n0 < 0 || n1 < 0 || nb != (long long)n0 + n1) {
            std::ostringstream m;
            m << "evenement " << i << " : prof_off donne " << nb << " noeuds, n_nodes = " << n0 << " + " << n1;
            err_ = m.str();
            return false;
        }
        for (int k = 0; k < 2; ++k) {
            const long long j = 2 * i + k;
            if (n_cut_[j] < 0 || n_pos_cut_[j] < 0 || n_pos_cut_[j] > n_cut_[j] || n_grid_[j] != n_nodes_[j] + n_cut_[j]) {
                std::ostringstream m;
                m << "evenement " << i << ", fragment " << k << " : n_grid = " << n_grid_[j] << ", n_nodes = " << n_nodes_[j]
                  << ", n_cut = " << n_cut_[j] << ", n_pos_cut = " << n_pos_cut_[j] << " incoherents";
                err_ = m.str();
                return false;
            }
        }
        if (frag_Z_[2 * i] >= 0 || frag_Z_[2 * i + 1] >= 0) has_truth_ = true;
    }
    return true;
}

void RecoFile::get_event(long long i, RecoEvent& ev) const
{
    ev.event_index = event_index_[i];
    ev.event_id = event_id_[i];
    for (int c = 0; c < 3; ++c) ev.vertex[c] = vertex_[3 * i + c];
    for (int c = 0; c < 6; ++c) ev.params[c] = params_[6 * i + c];
    ev.chi2_start = chi2_start_[i];
    ev.chi2_geom = chi2_geom_[i];
    ev.chi2_prof = chi2_prof_[i];
    ev.n_iter = n_iter_[i];

    long long off = prof_off_[i];
    for (int k = 0; k < 2; ++k) {
        FragProfile& p = ev.frag[k];
        long long j = 2 * i + k;
        p.n = n_nodes_[j];
        p.n_grid = n_grid_[j];
        p.n_cut = n_cut_[j];
        p.n_pos_cut = n_pos_cut_[j];
        p.end_pos10 = end_pos10_[j];
        p.end_pos25 = end_pos25_[j];
        p.L_base = L_base_[j];
        p.dL = dL_[j];
        p.not_contained = not_contained_[j];
        p.tail_ratio = tail_ratio_[j];
        p.tail_sigma = tail_sigma_[j];
        const std::vector<double>& u = (k == 0) ? u0_ : u1_;
        for (int c = 0; c < 3; ++c) p.u[c] = u[3 * i + c];
        p.Z = frag_Z_[j];
        p.A = frag_A_[j];
        p.KE_true = frag_KE_true_[j];
        p.label_cos = label_cos_[j];
        p.l.resize(p.n);
        p.val.resize(p.n);
        p.sig.resize(p.n);
        for (int m = 0; m < p.n; ++m) {
            p.l[m] = m * delta_;
            p.val[m] = prof_val_[off + m];
            p.sig[m] = prof_sig_[off + m];
        }
        off += p.n;
    }
}

double RecoFile::profile_integral(const FragProfile& p) const
{
    double q = 0.0;
    for (int m = 0; m < p.n; ++m) q += (m == 0 ? 0.5 * delta_ : delta_) * p.val[m];
    return q;
}
