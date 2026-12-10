#pragma once

// ---------------------------------------------------------------------------
// Partie commune du modele de generation (format 4) : dependances en angle et fin de profil, mesurees sur tous
// les profils etiquetes, tous Z ensemble (tache build_commun, fichier commun.dat), utilisees par le generateur.
//
// Angles d'un fragment (direction u dans le repere de la reco : plan des pads xy, derive selon z, rangees selon y) :
//   incl = atan(|u_z| / racine(u_x^2 + u_y^2)) (degres) ; psi = atan2(|u_x|, |u_y|) (degres, 0 = le long des
//   rangees) ; p = delta cos(incl) / pas des pads (longueur d'un noeud projetee sur le plan des pads, en pas).
//
// Grandeurs par profil, mesurees avec la table de son Z (decalage sh et echelle g ajustes ; residu
// r_m = q_m - g q_moy(x_m - sh) ; s_m = sigma_loc(x_m)), puis centrees sur leur Z :
//   variance du corps : moyenne de (r/s)^2 sur le corps, rapportee a la moyenne du Z, moins 1 ;
//   vertex : moyenne de (r/s)^2 aux noeuds 0 a 2 / variance du corps, rapportee a la moyenne du Z, moins 1 ;
//   rho_k : autocorrelation du residu reduit dans le corps, moins la moyenne du Z ;
//   fin_lit : position du dernier noeud >= q_thr (dernier pad allume) au-dela de la position attendue (point ou
//     g q_moy(x - sh) atteint q_thr), moins la mediane du Z (mm, positif = plus loin vers la fin de trace) ;
//     q_thr = seuil_pad_e x p / delta (e-/cm : un pad contient ~ 1/p noeuds). L'effet du seuil, qui depend de
//     l'inclinaison, est ainsi retire : le generateur le reproduit en coupant au meme seuil.
// Chaque grandeur centree y est decrite par f(incl) + g(psi) : moyennes par tranche (incl : n_incl tranches en
// quantiles ; psi : n_psi tranches egales sur [0, 90]), ajustement alterne, interpolation lineaire entre les
// centres des tranches (valeur du bord au-dela).
// Fin de profil : apres le dernier noeud >= q_thr, motif de noeuds nuls ('0', couronne 2 de la reco) et non nuls
// sous le seuil ('v', couronne 1) ; frequences des motifs par tranche d'inclinaison (n_motif tranches en quantiles) ;
// valeurs des 'v' en fraction de q_thr (quantiles par tranche), separement pour un 'v' qui suit le dernier noeud
// allume ou un autre 'v' (contigu) et pour un 'v' qui suit un '0' (apres zero).
// ---------------------------------------------------------------------------

#include "build_table.hpp"
#include "noise_check.hpp"
#include "reco_file.hpp"

#include <random>
#include <string>
#include <vector>

struct Prof;

struct Angles {
    double incl, psi, p;
};

// angles d'une direction u (non normalisee) ; u nul : incl = 0, psi = 0
void angles_from_u(const double u[3], double delta, double pitch_cm, Angles& a);

struct CommunModel {
    bool loaded;
    std::string path;
    double seuil_pad_e, pitch_cm, delta;
    int L;                                              // rho_k, k = 1 .. L
    std::vector<double> incl_c, psi_c;                  // centres des tranches
    std::vector<double> sig_f, sig_g, vtx_f, vtx_g, fin_f, fin_g;
    std::vector<std::vector<double> > rho_f, rho_g;     // [k - 1][tranche]
    std::vector<double> motif_edges;                    // bornes en inclinaison, n_motif + 1
    std::vector<std::vector<std::string> > motifs;      // par tranche, du plus frequent au moins frequent
    std::vector<std::vector<double> > motif_cum;        // probabilites cumulees
    std::vector<double> q_levels;                       // niveaux des quantiles des valeurs 'v'
    std::vector<std::vector<double> > v_contigu, v_apres;
    CommunModel() : loaded(false), seuil_pad_e(0), pitch_cm(0), delta(0), L(0) {}
};

// lecture de commun.dat ; leve std::runtime_error si le fichier est illisible ou incomplet
void read_commun(const std::string& path, CommunModel& m);

// f(x1) + g(x2), interpolation lineaire entre les centres
double eval_fg(const std::vector<double>& c1, const std::vector<double>& f, const std::vector<double>& c2,
               const std::vector<double>& g, double x1, double x2);
int nearest_index(const std::vector<double>& c, double x);

// seuil d'un pad ramene a un noeud (e-/cm)
double q_threshold(const CommunModel& m, const Angles& a);

// motif de fin tire pour cette inclinaison ; valeur d'un 'v' (fraction de q_thr)
const std::string& draw_motif(const CommunModel& m, double incl, std::mt19937& rng);
double draw_v(const CommunModel& m, double incl, bool apres_zero, std::mt19937& rng);

// noeud du dernier pad allume d'un profil ancre (Prof, x croissant depuis la fin) : x du dernier noeud (cote fin)
// tel que q >= q_thr ; false s'il n'y en a pas
bool lit_position(const Prof& pr, double q_thr, double& x_lit);

// decalage sh (cm/u, moindres carres sur la chute : 10 a 90 % du maximum de qt, elargie de 2 noeuds, sur +- 1/A,
// minimum affine par une parabole) puis echelle g (corps : qt >= 0.5 max) d'un profil aux noeuds
// (xn, v) par rapport au gabarit (xt, qt) ; balayage en deux temps (41 pas, puis 21 pas fins autour du minimum,
// resolution 1/(200 A)) ; false si l'ajustement est impossible
bool fit_shift_scale(const std::vector<double>& xn, const std::vector<double>& v, const std::vector<double>& xt,
                     const std::vector<double>& qt, int A, double delta, double& sh, double& g);

// fin du profil (mm, positif = plus loin vers la fin de trace) : dernier noeud >= q_thr (il, -1 s'il n'y en a pas)
// au-dela de sa position attendue (point ou g qt(x - sh) atteint q_thr, cote fin)
double fin_from_nodes(const std::vector<double>& xn, const std::vector<double>& v, const std::vector<double>& xt,
                      const std::vector<double>& qt, double g, double sh, int A, double q_thr, int& il);

// meme mesure pour un profil ancre (decalage et echelle ajustes sur le gabarit) ; false si impossible
bool fin_lit_prof(const Prof& pr, const std::vector<double>& xt, const std::vector<double>& qt, double q_thr,
                  double delta, double& fin_mm);

// rapports des noeuds du vertex k = 0, 1, 2 a la moyenne des noeuds 3 a 7 (reference sans noeud du vertex) ;
// false si le profil a moins de 8 noeuds ou si la reference est nulle
bool vertex_node_ratios(const Prof& pr, double r[3]);

// rapports au vertex d'un profil ancre : q1 / q2 et q0 / moyenne(q0 .. q4) (noeuds comptes depuis le vertex) ;
// false si le profil a moins de 5 noeuds ou si un denominateur est nul
bool vertex_ratios(const Prof& pr, double& r12, double& r0m5);

struct CommunParams {
    std::string table_dir;        // tables (format 3 ou 4) servant au calcul des residus
    std::string output_file;      // commun.dat ecrit
    double seuil_pad_e;           // seuil d'un pad (e-)
    double pitch_cm;              // pas des pads (cm)
    int n_incl, n_psi, n_motif, n_quant;
};

// tache build_commun : tous les fragments etiquetes (les deux fragments de chaque evenement), garde-fou applique
// (listes dans <dossier de output_file>/aberrants_commun), un Z est pris s'il a une table et au moins n_min profils
void run_build_commun(const RecoFile& rf, const BuildTableParams& sel, const NoiseCheckParams& np,
                      const CommunParams& cp);
