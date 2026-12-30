#ifndef LECTURE_HPP
#define LECTURE_HPP
#include <string>
#include <vector>
#include "config.hpp"

// Detecteur : lu dans /pads et /metadata du premier fichier de drift
struct Detecteur {
    std::vector<double> x, y;      // centre de chaque pad (cm), indice = identifiant du pad
    double demi;                   // demi-pas (pad + inter-pad) / 2
    double dkg, dga, DT_kg, DT_ga; // geometrie et diffusion transverse
    double aire;                   // somme des echantillons pour 1 electron collecte
};

// Un evenement : geometrie reconstruite et position de ses pads dans Donnees
struct Evenement {
    float v[3];        // vertex
    float u[2][3];     // directions : 0 = demi-plan y > 0, 1 = demi-plan y < 0
    long debut;        // premier pad dans pid / q
    int n;             // nombre de pads lus
};

struct Donnees {
    Detecteur det;
    std::vector<Evenement> evt;
    std::vector<int> pid;          // pads lus, tous evenements bout a bout
    std::vector<float> q;          // charge mesuree (e-) = somme des echantillons / aire
};

Donnees lire_donnees(const Config& cfg);
#endif
