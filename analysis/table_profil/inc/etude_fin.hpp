#pragma once
// etude_fin.hpp (build_tables) : etape "mesures" (reprise de etude_fin9 de table_etude)
//   ecrit dans dir : mu_eps.txt, mu_fin.txt, fin_z.txt, fin_phase.txt, couverture.txt, vertex_cases.txt,
//   vertex_g.txt (profils moyens, positions de fin et couverture par Z, lus par py/etude_trace11.py)

#include "etude_frag.hpp"

#include <map>
#include <string>
#include <vector>

struct ZMoyenne;
void etude_fin9(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                const std::string& dir);
