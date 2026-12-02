#pragma once

#include "detector.hpp"
#include "direction.hpp"
#include "event.hpp"
#include <random>

class Processor {
public:
    Processor(const DetectorConfig& cfg, uint64_t seed);

  // Traite un event complet.
  // angle_rad : angle entre les trajectoires de H et L (/event/angle du fichier d'input)
  void process(const EventInput &in, EventOutput &out, double angle_rad);
 
  // Réinitialise le générateur (un tirage par événement, indépendant du thread)
  void reseed(uint64_t seed);
    
private:
    DetectorConfig  m_cfg;
    std::mt19937_64 m_rng;  // propre à cette instance → safe OpenMP
  std::normal_distribution<double> m_N01{0.0, 1.0} ;
    
    // Tire un vertex uniforme dans le disque de rayon vertex_r_max
    // type1 : (va=vx, vb=vy), type2 : (va=vx, vb=vz)
    void draw_vertex(double& va, double& vb);

    // Construit la trace 3D d'un fragment depuis le vertex dans une direction.
    // va, vb : coordonnées du vertex selon le type (voir draw_vertex)
    void build_trace(const FragmentInput& frag_in,
                     const Direction& dir,
                     double va, double vb,
                     FragmentOutput& out);
};
