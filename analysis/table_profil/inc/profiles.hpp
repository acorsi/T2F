#pragma once

// ---------------------------------------------------------------------------
// Profils etiquetes, selectionnes et ancres : partie commune aux taches build_table et noise_check.
//
// Pour chaque fragment retenu (etiquete, dans [Z_min, Z_max], contenu si require_contained, n'atteignant pas la
// grille si dkg > 0, au moins 2 noeuds apres n_skip) :
//   - profil q(s) lineaire entre les noeuds (noeud m en s = m delta), demi-chapeau au vertex, dernier chapeau
//     entier : q s'annule en s = n_nodes delta, origine de r ;
//   - abscisse x = r / A (cm/u), r = n_nodes delta - s ;
//   - ancrage : point ou l'integrale de q dx depuis la fin vaut Q_ref (e-/u), calcul exact sur le profil lineaire ;
//     x = 0 a l'ancrage, x > 0 vers le vertex.
// ---------------------------------------------------------------------------

#include "build_table.hpp"
#include "reco_file.hpp"

#include <map>
#include <string>
#include <vector>

// un profil range depuis la fin : x croissant (x[0] = fin du profil, q[0] = 0 ; dernier point = premier noeud
// garde, cote vertex). Apres recalage, x = 0 au point d'ancrage. Le point j >= 1 est le noeud m = n_nodes - j.
struct Prof {
    long ev;                      // indice de l'evenement dans le fichier de reco
    int frag;                     // fragment (0 ou 1)
    int A;
    int n_nodes;
    double keA;                   // energie apparente par nucleon (MeV/u) = W x integrale du profil / A
    double u[3];                  // direction du fragment (reco_profil) ; 0 si inconnue
    std::vector<double> x;        // cm/u
    std::vector<double> q;        // e-/cm
};

// comptages par Z
struct ZCount {
    long n_sel;      // etiquetes, contenus, dans [Z_min, Z_max]
    long n_grid;     // ecartes : trace atteignant la grille
    long n_short;    // ecartes : moins de 2 noeuds apres n_skip
    long n_ecart;    // ecartes : integrale totale < Q_ref
    ZCount() : n_sel(0), n_grid(0), n_short(0), n_ecart(0) {}
};

// comptages globaux
struct SelectionStats {
    long n_ev;       // evenements lus
    long n_frag;     // fragments examines (un ou deux par evenement selon one_fragment)
    long n_lab, n_notc;
    long n_H, n_L;   // one_fragment = 1 : fragments lourds / legers tires (evenements a deux fragments etiquetes)
    SelectionStats() : n_ev(0), n_frag(0), n_lab(0), n_notc(0), n_H(0), n_L(0) {}
};

// nombre d'evenements a traiter : min(n_events, nombre du fichier) ; n_events = 0 : tous
long long events_to_process(const RecoFile& rf, long long n_events);

// fragment(s) a traiter dans un evenement. one_fragment = 0 : les deux (k_first = 0, k_last = 1).
// one_fragment = 1 : un seul, lourd ou leger avec probabilite 1/2 (tirage u = 0 ou 1 fourni par l'appelant,
// un tirage par evenement). Lourd = plus grand A vrai ; si les deux A ne sont pas connus ou sont egaux, le tirage
// choisit directement le fragment 0 ou 1. is_heavy : 1 lourd, 0 leger, -1 indetermine.
void pick_fragment(const RecoEvent& ev, int one_fragment, int u, int& k_first, int& k_last, int& is_heavy);

// integrale cumulee de q sur x (trapezes, exacte pour un profil lineaire par morceaux), I[0] = 0
void cumulative(const std::vector<double>& x, const std::vector<double>& q, std::vector<double>& I);

// abscisse xa ou l'integrale cumulee atteint Q (resolution exacte du second degre entre deux points) ;
// false si l'integrale totale est inferieure a Q
bool anchor_position(const std::vector<double>& x, const std::vector<double>& q,
                     const std::vector<double>& I, double Q, double& xa);

// interpolation lineaire sur les n premiers points (x croissant) ; hors bornes : valeur du bord
double interp_at(const std::vector<double>& x, const std::vector<double>& y, size_t n, double xv);

// cree le dossier s'il n'existe pas (leve std::runtime_error en cas d'echec)
void make_dir(const std::string& d);

// profil ancre a partir des valeurs aux noeuds val[0 .. n-1] (noeud 0 au vertex) d'un fragment de masse A ;
// keA = W x integrale / A. Renvoie 0 si le profil est construit, 1 s'il a moins de 2 noeuds apres n_skip,
// 2 si son integrale totale est inferieure a Q_ref.
int make_prof(int A, const double* val, int n, double delta, double W_eV, double Q_ref, int n_skip, Prof& pr);

// selection et ancrage de tous les fragments etiquetes ; only_Z vide : tous les Z de [Z_min, Z_max],
// sinon seulement ces Z. Parametres utilises : W_eV, eps_ref, Z_min, Z_max, require_contained, n_skip, dkg,
// n_events, one_fragment, seed. Le fragment est choisi avant les coupures : si le fragment tire est ecarte,
// l'evenement ne fournit rien (pas de repli sur l'autre fragment, qui biaiserait la selection).
void collect_profiles(const RecoFile& rf, const BuildTableParams& par, const std::vector<int>& only_Z,
                      std::map<int, std::vector<Prof> >& byZ, std::map<int, ZCount>& cnt, SelectionStats& st);
