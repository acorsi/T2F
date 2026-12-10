#pragma once

// ---------------------------------------------------------------------------
// etude_residu (etude temporaire, a supprimer ensuite) : selection des fragments
// etiquetes et ancrage "fin" des profils, comme make_prof de table_profil (l'ancrage "total"
// est fait ensuite par etude_residus, qui a besoin du profil moyen) :
//   le profil est lu depuis la fin de trace (point ou il s'annule, s = n delta),
//   x = r / A (cm/u), integrale de q dx depuis la fin (trapezes) ;
//   ancrage x_a : point ou cette integrale vaut Q_ref = eps_ref / W (e-/u) ;
//   noeud m (m = 0 au vertex) en x_m = (n - m) delta / A - x_a.
// ---------------------------------------------------------------------------

#include "reco_file.hpp"

#include <string>
#include <vector>

struct EtudeParams {
    std::string input_file;
    std::string output_dir;
    double W_eV;              // eV par electron
    double eps_ref;           // MeV/u, energie apparente restante au point d'ancrage
    double pad_pitch_cm;      // pas des pads (cm), pour p = delta cos(incl) / pas
    int n_events;             // 0 = tous
    int one_fragment;         // 1 : un fragment par evenement, tire au hasard ; 0 : les deux
    int seed;
    int parite;               // 0 : tous les evenements ; 1 : indices pairs ; 2 : indices impairs
    int require_contained;    // 1 : fragments non contenus ecartes
    int exclure_rallonges;    // 1 : fragments rallonges par la reco (dL > 0) ecartes
    int n_incl;               // tranches d'inclinaison (quantiles)
    int n_min;                // profils minimum pour analyser un Z
    int n_min_pt;             // profils minimum en un point de grille
    int max_lag;              // ecart maximum (noeuds) pour les correlations
    int mu_sous_pas;          // profil moyen calcule sur une grille de pas delta / (A_moy x mu_sous_pas)
    std::string trace_Z;      // liste de Z pour les graphes (lue par etude_trace.py seulement)
    // etape 2
    int etape;                // 1 ou 2
    std::vector<double> eps_liste;   // etape 2 : valeurs d'eps_ref (MeV/u), une analyse par valeur
    int n_psi;                // tranches de psi (egales sur 0 - 90 degres)
    int interieur_fin;        // interieur : noeuds a au moins interieur_fin noeuds de la fin
    int interieur_vertex;     //   et a au moins interieur_vertex noeuds du vertex
    int n_bord;               // positions tabulees pres de la fin et pres du vertex (noeuds)
    // etape 3
    std::vector<std::string> ancrages;   // "fin" (integrale depuis la fin = eps_ref) et/ou "total" (charge totale)
    int ancrage_iter;         // ancrage total : iterations (profil moyen, placement des profils)
    std::vector<double> incl_bornes;     // bornes des tranches d'inclinaison (degres) ; vide : quantiles (n_incl)
    // etape 4 (coupures, garde-fou, modes propres)
    double theta_cible_max;   // degres : angle a la normale a la cible (axe y du faisceau), on garde |u_y| >= cos(.) ; 90 = pas de coupure
    double incl_max;          // degres : inclinaison par rapport au plan de l'anode (|u_z| = sin(incl)) ; 90 = pas de coupure
    double k_aberrant;        // garde-fou : seuil sur log(chi2) a k ecarts robustes de la mediane ; 0 = pas de garde-fou
    int n_min_cov;            // etape 3 : profils minimum dans une cellule (tranche, longueur) pour sa matrice
    int n_modes;              // etape 3 : modes detailles (vecteurs propres, coefficients)
    int bord_fin_modele;      // etape 3 : modele simple, noeuds de bord cote fin (rho propre a chaque position)
    int bord_vertex_modele;   //   et cote vertex
    // etape 4 (decalage du front de chute)
    int dec_iter;             // iterations : ajustement des decalages, profil moyen realigne
    int n_fit_fin;            // noeuds de la fin du profil utilises pour ajuster le decalage
    double s_max_mm;          // decalage balaye dans [-s_max_mm, s_max_mm] (mm, le long de la trace)
    // etape 6 (dans l'etape 3) : contrainte de charge, noeuds de fin
    int n_fin_exclus;         // derniers noeuds exclus de la comparaison du corps (etudies a part)
    // etape 5 (test de recombinaison)
    int don_k_min, don_k_max; // nombre de donneurs melanges par profil genere : tire au hasard dans [min, max]
    std::vector<double> don_dz_liste;    // largeurs successives de la fenetre en Z (+- dz) des donneurs, croissantes
    int don_min;              // on elargit la fenetre tant qu'il y a moins de don_min candidats
    int don_voisins;          // donneurs candidats les plus proches en position de fin
    std::vector<std::string> don_poids_liste;   // variantes de poids : copie, signe, absnorm, exp2
    double n_extrap;          // nombre de profils generes vise, pour extrapoler la reutilisation des donneurs
    int memo_n;               // test de memorisation : nombre de cibles echantillonnees (0 = pas de test)
    int cadre_donneur;        // 1 : profil genere place pour que sa fin soit a la position de fin de ses donneurs
    int moy_voisins;          // voisins (les plus proches en position de fin) pour la moyenne de e et de log r, sans les donneurs
    int fin_rapport;          // derniers noeuds du profil genere poses par rapport au noeud precedent (rapport des donneurs)
    int raccord_fin;          // derniers noeuds pris du donneur principal, raccordes au corps melange (0 = pas de raccord)
    double raccord_reg;       // regularisation de la covariance corps-corps : + raccord_reg x moyenne de sa diagonale
    int seg_min, seg_max;     // variante seg : longueurs des segments (noeuds), tirees depuis la fin
    int raccord_min;          // donneurs minimum dans la cellule (tranche, n) pour estimer la covariance du raccord
    // etape 7 (position de fin)
    std::vector<double> fin_dz_liste;    // largeurs successives de la fenetre en Z (+- dz) des groupes
    int fin_n_min;            // fragments non rallonges minimum par (region de KE/A, tranche d'inclinaison)
    double fin_phase;         // etape 8 : demi-largeur de la fenetre de phase (fraction de pas)
    int fin_k_min;            // etape 8 : candidats minimum dans la fenetre de phase (sinon fenetre doublee)
    int fin_n_tirages;        // etape 8 : tirages par cible
    int extrap_m0;            // etape 9 : indice depuis le vertex a partir duquel un noeud compte comme "corps"
    double extrap_frac;       // etape 9 : quantile de KE/A par Z en dessous duquel on garde les profils (jeu 1)
    int cible_complete;       // etape 5 : 1 = generateur complet (n, fin et rallonge tires ; la cible ne donne que
                              //   Z, A, Q, inclinaison)
    int norm_corps;           // etape 5, variante seg : 1 = residus en normalisation corps (sigma corps x g(m))
    int taille_delta;         // etape 5 (norm_corps) : donneurs de n - taille_delta noeuds (allonger > 0, raccourcir < 0)
    int don_dz_min;           // etape 5 : donneurs de |Z_donneur - Z| >= don_dz_min seulement (test ; 0 = tous)
    int raccord_fen;          // etape 5 (norm_corps) : noeuds deja construits utilises pour le raccord
    int don_n_ecart;          // etape 5 (norm_corps, seg) : >= 0 = donneurs de toutes tailles, |n_d - n| >= don_n_ecart,
                              //   choisis par segment ; -1 = donneurs de n - taille_delta noeuds (ancien test)
    int don_n_sens;           // avec don_n_ecart >= 0 : 0 = les deux sens, -1 = donneurs plus courts seulement (allongement
                              //   pur), +1 = plus longs seulement (raccourcissement pur)
    int don_fin_hasard;       // etape 5, controle : 1 = voisins tires au hasard dans la classe, pas par position de fin
    int corr_dend;            // etape 5 (norm_corps) : 1 = residu transporte corrige de l'ecart de position de fin
    int centrage_n;           // etape 5 (norm_corps) : 1 = residus centres par cellule (tranche, n), moyenne cible extrapolee
    std::vector<double> z_caches;      // etape 5, test B : Z caches (ni donneurs, ni lois ; cibles seulement, toutes
                                       //   parites) ; vide = fonctionnement normal
    std::string ingredients_caches;    // etape 5, test B : ingredients extrapoles des Z caches (etude_trace11.py)
    // reserve : evenements d'indice i (ordre du fichier) avec i % reserve_modulo == reserve_reste ;
    //   reserve = 0 : ignoree ; 1 : exclue (construction des tables) ; 2 : seule gardee (validation)
    int reserve;
    int reserve_modulo;
    int reserve_reste;
    // etape 11 (tables) : Z hors de l'ensemble etiquete et leurs ingredients (etude_trace11.py, ingredients_hors.txt)
    std::vector<double> z_hors;
    std::string ingredients_hors;
    std::string prolongement_mu;       // etape 5 : profil moyen des Z etiquetes prolonge cote vertex (etude_trace11.py,
                                       //   prolongement_etiquetes.txt) ; vide = pas de prolongement
};

struct EtudeFrag {
    long ev;                  // indice de l'evenement dans le fichier
    int k;                    // fragment 0 ou 1
    int Z, A, n;              // verite ; nombre de noeuds
    double incl, psi, p;      // inclinaison et azimut (degres), pads par noeud
    double Q;                 // charge du profil (e-)
    double keA;               // energie apparente par nucleon (MeV/u)
    double xa;                // position de l'ancrage depuis la fin (cm/u)
    double L_base, dL, tail_ratio, tail_sigma;   // reco_profil : longueur avant rallonge, rallonge (cm), queue
    int n_grid, n_cut, n_pos_cut;               // reco_profil : grille ajustee, noeuds tronques, dont > 0
    double end10, end25;                        // reco_profil : passage sous 10 % (25 %) du max (cm depuis le vertex)
    double s;                 // etape 4 : decalage du profil (cm/u, cumule) ; 0 sinon
    double cnorm;             // etape 4 : facteur c (profil modele = c mu(x)) ; 1 sinon
    std::vector<double> q;    // q[m] (e-/cm), m = 0 au vertex
    std::vector<double> x;    // x[m] (cm/u), x = 0 a l'ancrage, x > 0 vers le vertex
    // remplis par etude_residus (vides si le Z n'est pas analyse) ; NaN la ou le residu n'est pas defini
    std::vector<double> r;    // residu q_m - mu_Z(x_m) (e-/cm)
    std::vector<double> e;    // residu reduit (r - moyenne de la case) / sigma de la case
    std::vector<double> mun;  // mu_Z(x_m) au noeud (e-/cm)
    std::vector<int> b;       // case de position du noeud (point de grille le plus proche), -1 sinon
};

struct EtudeSelCount {
    long n_ev, n_vus, n_etiq, n_notc, n_ral, n_theta, n_incl, n_court, n_ancrage, n_garde, n_reserve;
    EtudeSelCount() : n_ev(0), n_vus(0), n_etiq(0), n_notc(0), n_ral(0), n_theta(0), n_incl(0), n_court(0), n_ancrage(0), n_garde(0), n_reserve(0) {}
};

// angles de la direction u : incl = atan(|uz| / racine(ux^2 + uy^2)), psi = atan2(|ux|, |uy|) (degres) ;
// p = delta cos(incl) / pas des pads
void etude_angles(const double u[3], double delta, double pitch_cm, double& incl, double& psi, double& p);

// ancrage "fin" d'un profil (q[m], m = 0 au vertex, n noeuds) ; renvoie false si l'integrale totale est < Q_ref
bool etude_ancrage(const std::vector<double>& q, int n, int A, double delta, double Q_ref, double& xa);

// selection et ancrage de tous les fragments retenus
void etude_select(const RecoFile& rf, const EtudeParams& par, std::vector<EtudeFrag>& out, EtudeSelCount& c);
