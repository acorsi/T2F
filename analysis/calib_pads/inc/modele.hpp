#ifndef MODELE_HPP
#define MODELE_HPP
#include <vector>
#include "lecture.hpp"

// Parametres ajustes. Charge mesuree sur un pad = (charge vraie) / k, et
// charge vraie moyenne = exp(f[uz] - att * d) * somme_m c[m] * (longueur de trace vue par le pad au noeud m)
struct Parametres {
    std::vector<double> lnk;   // ln k de chaque pad
    std::vector<double> c;     // profils moyens (e-/cm) : noeuds de la classe 0, puis de la classe 1
    std::vector<double> f;     // correction par tranche de uz (ln)
    double att;                // attachement (1/cm)
    int fin[2];                // par classe : a partir de ce noeud, le profil est impose a 0 (fin des traces)
    std::vector<double> var;   // variance relative de la charge, par classe et par tranche de l
};

// Sommes sur les evenements, par cellule (pad, tranche de uz, classe)
struct Sommes {
    std::vector<double> n, y, poids, d, V;     // V : 2*K valeurs par cellule
    std::vector<double> res2, pred2;           // par classe et tranche de l : sert a la variance
    void init(size_t n_cel, int nc);
    void ajoute(const Sommes& s);
};

class Modele {
public:
    Modele(const Config& cfg, const Detecteur& det);
    int K;              // noeuds par profil
    int NU;             // tranches de uz
    int n_pads;
    double derive() const { return det.dkg; }   // longueur de derive (cm)
    size_t n_cellules() const { return (size_t)n_pads * NU * 2; }
    // Parcourt tous les evenements. premiere = true : pas encore de profil, donc pas de coupure en charge
    Sommes parcourt(const Donnees& D, const Parametres& P, bool premiere) const;
private:
    Config cfg;
    Detecteur det;
    std::vector<std::vector<int> > voisins;   // pads proches de chaque case d'une grille fine du plan
    int ng;
    double pas_g, bord;
    void traite(const Donnees& D, const Evenement& E, const Parametres& P, bool premiere, Sommes& S,
                std::vector<int>& place, std::vector<double>& H) const;
};
#endif
