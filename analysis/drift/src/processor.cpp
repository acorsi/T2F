#include "processor.hpp"
#include <cmath>
#include <iostream>

Processor::Processor(const DetectorConfig& cfg, uint64_t seed)
    : m_cfg(cfg), m_rng(seed)
{}

void Processor::reseed(uint64_t seed) {
    m_rng.seed(seed);
    m_N01.reset();
}

void Processor::draw_vertex(double& va, double& vb) {
    // (vx, vz) dans le plan XZ (vertex en y=0)
    std::uniform_real_distribution<double> dist(-m_cfg.vertex_r_max,
                                                 m_cfg.vertex_r_max);
    double r = m_cfg.vertex_r_max;
    while (true) {
        double a = dist(m_rng);
        double b = dist(m_rng);
        if (a*a + b*b <= r*r) { va = a; vb = b; return; }
    }
}

void Processor::build_trace(const FragmentInput& frag_in,
                             const Direction& dir,
                             double va, double vb,
                             FragmentOutput& out)
{
    const EmissionAxis axis = m_cfg.emission_axis;
    const double ux   = dir.ux(axis);
    const double uy   = dir.uy(axis);
    const double uz   = dir.uz(axis);
    const double step = m_cfg.step_size;
    const double z_grid = m_cfg.z_grid();

    const size_t N = frag_in.raw_trace.size();
    out.x.clear();          out.x.reserve(N);
    out.y.clear();          out.y.reserve(N);
    out.z.clear();          out.z.reserve(N);
    out.dE.clear();         out.dE.reserve(N);
    out.n_electrons.clear();out.n_electrons.reserve(N);
    out.sigma_T.clear();    out.sigma_T.reserve(N);
    out.sigma_L.clear();    out.sigma_L.reserve(N);

    for (size_t i = 0; i < N; ++i) {
        double xi, yi, zi;

	// raw_trace[i] = energie perdue entre i*step et (i+1)*step le long de la trace :
	// le voxel est place au milieu de son intervalle
	const double s_mid = step * ((double)i + 0.5);
	xi = va   + s_mid * ux;
	yi =        s_mid * uy;  // vertex en y=0
	zi = m_cfg.dkg / 2.0 + vb + s_mid * uz;  // cible centrée à dkg/2
	
        // Condition d'arrêt
        if (zi >= z_grid ) break;

        out.x.push_back(xi);
        out.y.push_back(yi);
        out.z.push_back(zi);
        out.dE.push_back(frag_in.raw_trace[i]);

	//On calcule la fluctation statistique du nombre d'électron
        double ne, n;
	ne = frag_in.raw_trace[i] / m_cfg.W ;
	if(ne<=0) {
	  n=0 ;
	}else if(ne>30) {
          double sigma = sqrt(m_cfg.Fano * ne);
	  n = std::max(0.0, std::round(ne + sigma* m_N01(m_rng))) ;
	}else{
          std::poisson_distribution<int> P(ne);
	  n = static_cast<double>(P(m_rng)) ;
        }

	out.n_electrons.push_back(n) ;        
        out.sigma_T.push_back(m_cfg.sigma_T(zi));
        out.sigma_L.push_back(m_cfg.sigma_L(zi));
    }
}

void Processor::process(const EventInput& in, EventOutput& out, double angle_rad){
    double va, vb;
    draw_vertex(va, vb);


    Direction dH = draw_direction(m_rng);

    std::uniform_real_distribution<double> dist_psi(0.0, 2.0 * M_PI);
    double psi   = dist_psi(m_rng);
    double alpha = M_PI - angle_rad;   // angle_rad = pi pour dos a dos 
    Direction dL = opposite_with_deviation(dH, m_cfg.emission_axis, alpha, psi);

    out.H.vx = va; out.H.vy = 0.0; out.H.vz = m_cfg.dkg / 2.0 + vb;
    out.L.vx = va; out.L.vy = 0.0; out.L.vz = m_cfg.dkg / 2.0 + vb;
        
    out.H.dir = dH;
    out.L.dir = dL;

    build_trace(in.H, dH, va, vb, out.H);
    build_trace(in.L, dL, va, vb, out.L);
}
