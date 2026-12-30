#ifndef AJUSTEMENT_HPP
#define AJUSTEMENT_HPP
#include <vector>
#include "modele.hpp"

struct Resultat {
    Parametres par;
    std::vector<double> err;       // erreur statistique estimee sur ln k (0 si non calibre)
    std::vector<double> coups;     // traversees utilisees par pad
    std::vector<int> calibre;      // 1 si le pad est calibre
};

Resultat ajuste(const Config& cfg, const Modele& mod, const Donnees& D);
#endif
