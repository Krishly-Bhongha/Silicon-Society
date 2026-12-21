#include "silsoc/physiology.hpp"

#include <algorithm>

namespace silsoc {

double idle_fraction(const BodyParams& p, double temperature) {
    if (p.t_hot <= p.t_cool) return p.rho_cool;
    const double x = std::clamp((temperature - p.t_cool) / (p.t_hot - p.t_cool), 0.0, 1.0);
    return p.rho_cool + x * (p.rho_hot - p.rho_cool);
}

Drain compute_drain(const BodyParams& p, double temperature, double e_full, double wear,
                    double e_held, double e_compute_used) {
    Drain d;
    d.idle = (p.body_drain + idle_fraction(p, temperature) * e_full) * (1.0 + p.wear_a * wear);
    d.leak = p.self_discharge * std::max(0.0, e_held);
    d.compute = std::max(0.0, e_compute_used);
    return d;
}

double reversible_wear_increment(const BodyParams& p, double temperature, double compute_fraction) {
    const double hot = std::max(0.0, temperature - p.t_cool);
    return p.rev_wear_rate + p.heat_wear_coef * hot * std::clamp(compute_fraction, 0.0, 1.0);
}

}  // namespace silsoc
