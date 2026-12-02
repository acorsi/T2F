#pragma once

#include <cmath>
#include <random>
#include "detector.hpp"

// ---------------------------------------------------------------------------
// Direction d'un fragment
//
// Type1 (EmissionAxis::Z) : theta par rapport à Z
//   ux = sin(theta)*cos(phi)
//   uy = sin(theta)*sin(phi)
//   uz = cos(theta)          ← composante principale
//
// Type2 (EmissionAxis::Y) : theta par rapport à Y
//   ux = sin(theta)*cos(phi)
//   uy = cos(theta)          ← composante principale
//   uz = sin(theta)*sin(phi)
// ---------------------------------------------------------------------------

struct Direction {
    double theta;   // polaire [0, pi/2] par rapport à l'axe d'émission
    double phi;     // azimutal [0, 2pi]

    // Direction opposée (second fragment)
    Direction opposite() const {
        return { M_PI - theta, phi + M_PI };
    }

    // Vecteur unitaire cartésien selon l'axe d'émission
    double ux(EmissionAxis axis) const {
        return std::sin(theta) * std::cos(phi);
    }

    double uy(EmissionAxis axis) const {
        if (axis == EmissionAxis::Y) return std::cos(theta);
        return std::sin(theta) * std::sin(phi);
    }

    double uz(EmissionAxis axis) const {
        if (axis == EmissionAxis::Z) return std::cos(theta);
        return std::sin(theta) * std::sin(phi);
    }
};

// Tire une direction uniforme sur la sphère complète (4π), en excluant la
// bande équatoriale [80°,100°] des deux côtés (trajectoires rasantes)
inline Direction draw_direction(std::mt19937_64& rng) {
  const double cos_theta_min = std::cos(80.0 * M_PI / 180.0);  // ≈ 0.17365
  //    const double cos_theta_min = std::cos(70.0 * M_PI / 180.0);  // ≈ 0.17365
  std::uniform_real_distribution<double> dist_mag(cos_theta_min, 1.0);
  //    std::uniform_real_distribution<double> dist_mag(0.15,cos_theta_min);
    std::uniform_real_distribution<double> dist_phi(0.0, 2.0 * M_PI);
    //    std::uniform_real_distribution<double> dist_phi(M_PI/2.-0.1, M_PI/2.+0.1);    
    std::uniform_int_distribution<int>     dist_sign(0, 1);

    double mag       = dist_mag(rng);
    double cos_theta = (dist_sign(rng) == 0) ? mag : -mag;
    double phi       = dist_phi(rng);
    return { std::acos(cos_theta), phi };
}

// Direction (theta, phi) a partir d'un vecteur unitaire cartesien
inline Direction direction_from_vector(double ux, double uy, double uz, EmissionAxis axis) {
    double c = (axis == EmissionAxis::Y) ? uy : uz;   // composante selon l'axe d'emission
    double s = (axis == EmissionAxis::Y) ? uz : uy;   // composante en sin(theta) sin(phi)
    if (c >  1.0) c =  1.0;
    if (c < -1.0) c = -1.0;
    double phi = std::atan2(s, ux);
    if (phi < 0.0) phi += 2.0 * M_PI;
    return { std::acos(c), phi };
}

// Direction du second fragment : opposee a dH, puis ecartee de alpha (rad)
// autour de cette direction opposee, avec l'azimut psi (rad) de l'ecart.
// alpha = 0 redonne dH.opposite().
inline Direction opposite_with_deviation(const Direction& dH, EmissionAxis axis,
                                         double alpha, double psi) {
    // v = -uH
    double vx = -dH.ux(axis), vy = -dH.uy(axis), vz = -dH.uz(axis);

    // vecteur auxiliaire non parallele a v
    double ax = 1.0, ay = 0.0, az = 0.0;
    if (std::fabs(vx) > 0.9) { ax = 0.0; ay = 1.0; }

    // e1 = (a x v) normalise
    double e1x = ay * vz - az * vy;
    double e1y = az * vx - ax * vz;
    double e1z = ax * vy - ay * vx;
    double n = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
    e1x /= n; e1y /= n; e1z /= n;

    // e2 = v x e1
    double e2x = vy * e1z - vz * e1y;
    double e2y = vz * e1x - vx * e1z;
    double e2z = vx * e1y - vy * e1x;

    double ca = std::cos(alpha), sa = std::sin(alpha);
    double cp = std::cos(psi),   sp = std::sin(psi);

    double ux = ca * vx + sa * (cp * e1x + sp * e2x);
    double uy = ca * vy + sa * (cp * e1y + sp * e2y);
    double uz = ca * vz + sa * (cp * e1z + sp * e2z);

    return direction_from_vector(ux, uy, uz, axis);
}
