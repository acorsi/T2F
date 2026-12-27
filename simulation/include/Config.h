#pragma once

#include <string>

struct Config {
    bool sequential = false;
    int parallel = 1;
    long long events = 2000000;
    long long skipgefline = 0;

    std::string elossmodel = "G4";
    std::string elosstreat = "corr";
    std::string evgenerator = "corr";

    double stepsize = 2;
    double pressure = 0;       // mbar, obligatoire dans le fichier
    double temperature = 0;    // degres C, obligatoire dans le fichier
    unsigned int seed = 0;     // 0 : graine tiree au hasard

    std::string straggling_model = "yang";        // bohr_legacy, bohr, yang
    std::string yang_constants = "molecular";     // atomic, molecular
    double straggling_factor = 1.0;               // multiplie sigma

    std::string text;                             // copie du fichier, pour les metadonnees
};

Config readConfig(const std::string& filename);
