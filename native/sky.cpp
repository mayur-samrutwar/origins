// Independent scalar evaluation of the two-stream kernel in origins/solar.py.
// A worker owns disjoint wavelengths. Each column is added bottom-up, then
// back-substituted from space. There are no shared floating-point reductions.
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
namespace {
double integral(double k, double x) { return k == 0 ? x : -std::expm1(-k * x) / k; }
struct Layer {
    double r, t, d, sd, su;
};

Layer slab(double absorb, double scatter, double mu) {
    const double md = 1 / std::sqrt(3.), q = 1 / mu;
    const double tau = absorb + scatter, omega = tau > 0 ? scatter / tau : 0;
    const double k = std::sqrt(std::max(0., 1 - omega)) / md;
    const double a = (1 - omega / 2) / md, b = omega / (2 * md);
    const double z = std::exp(-k * tau), J = integral(2 * k, tau);
    const double scale = 2 / (1 + z * z + 2 * a * J);
    const double d = std::exp(-q * tau);
    double sd, su;
    if (k * tau < 1.e-7) {
        const double f = integral(q, tau);
        const double m =
            tau < 1.e-4 ? tau * tau * (.5 - q * tau / 3 + std::pow(q * tau, 2) / 8) : (f - tau * d) / q;
        const double c = omega * q * scale * z / 2;
        sd = c * (f + m / md);
        su = c * (f + (tau * f - m) / md);
    } else {
        const double F = integral(k + q, tau);
        const double G = std::exp(-std::min(k, q) * tau) * integral(std::abs(k - q), tau);
        sd = (G + z * F + (G - z * F) / (k * md)) * omega * q * scale / 4;
        su = (F + z * G + (F - z * G) / (k * md)) * omega * q * scale / 4;
    }
    return {scale * b * J, scale * z, d, sd, su};
}

// Integrate the weakly absorbing limit without subtracting two similar fluxes.
// See origins/weak_absorption.py for the boundary-value problem and expansion.
double mean_flux(double a, double r, double mu, double beam, double endpoints) {
    const double md = 1 / std::sqrt(3.);
    const double tau = a + r, z2 = a * tau / (md * md), b = tau / mu;
    double j;
    if (b < .5) {
        double term = b;
        j = 0;
        for (int k = 0; k <= 12; ++k) {
            double c0 = .5 / ((k + 2) * (k + 3));
            double c1 = (-1. / (k + 2) + 2. / (k + 4) - 1. / (k + 5)) / 24;
            j += term * (c0 + z2 * c1);
            term *= -b / (k + 1);
            if (std::abs(term) < 1.e-18 * b)
                break;
        }
    } else {
        double e = std::exp(-b);
        double m1 = -std::expm1(-b) / b - e, m2 = 2 * m1 / b - e, m3 = 3 * m2 / b - e,
               m4 = 4 * m3 / b - e;
        j = .5 * (m1 - m2) + z2 * (-m1 + 2 * m3 - m4) / 24;
    }
    return beam * (-std::expm1(-b) / tau + r * j / (md * md)) +
           endpoints * (.5 - z2 / 24 + z2 * z2 / 240) / md;
}

struct Interface {
    double reflect, source, transmit, diffuse, direct;
};
} // namespace
// Matrices are contiguous [altitude, wavelength]. Return a residual per wavelength.
extern "C" int sky_field(int nz, int nw, int threads, const double *absorb, const double *scatter,
                         const double *photons, double mu, double albedo, double *field,
                         double *residual) {
    if (nz < 1 || nz > 512 || nw < 1 || nw > 32000 || threads < 1 || threads > 64 ||
        !(mu > 0 && mu <= 1))
        return 1;
    auto solve = [&](int t) {
        const double md = 1 / std::sqrt(3.);
        Interface levels[513];
        for (int w = t * nw / threads; w < (t + 1) * nw / threads; ++w) {
            levels[0] = {albedo, albedo, 0, 0, 0};
            for (int z = 0; z < nz; ++z) {
                const int i = z * nw + w;
                auto p = slab(absorb[i], scatter[i], mu);
                auto &lo = levels[z], &hi = levels[z + 1];
                const double den = 1 - p.r * lo.reflect;
                lo.transmit = p.t / den;
                lo.diffuse = (p.sd + p.r * lo.source * p.d) / den;
                lo.direct = p.d;
                hi.reflect = p.r + p.t * lo.reflect * lo.transmit;
                hi.source = p.su + p.t * (lo.reflect * lo.diffuse + lo.source * p.d);
            }
            double direct = 1, down = 0, up = levels[nz].source, loss = 0;
            const double escaped = up;
            for (int z = nz - 1; z >= 0; --z) {
                const int i = z * nw + w;
                const auto q = levels[z];
                const double d = q.direct * direct, f = q.transmit * down + q.diffuse * direct;
                const double u = q.reflect * f + q.source * d;
                double lost = (direct + down - up) - (d + f - u);
                if (absorb[i] == 0)
                    lost = 0;
                else if (absorb[i] < 1.e-6 && absorb[i] * (absorb[i] + scatter[i]) < md * md * 1.e-5)
                    lost = absorb[i] * mean_flux(absorb[i], scatter[i], mu, direct, down + up + f + u);
                if (lost < -1.e-10 || !std::isfinite(lost))
                    lost = NAN;
                else
                    lost = std::max(lost, 0.);
                field[i] = absorb[i] > 0 ? lost * (photons[w] * mu) / absorb[i] : 0;
                loss += lost;
                direct = d;
                down = f;
                up = u;
            }
            residual[w] = loss + (1 - albedo) * (direct + down) + escaped - 1;
        }
    };
    std::vector<std::thread> pool;
    try {
        for (int t = 1; t < threads; ++t)
            pool.emplace_back(solve, t);
        solve(0);
    } catch (...) {
        for (auto &worker : pool)
            worker.join();
        return 2;
    }
    for (auto &worker : pool)
        worker.join();
    return 0;
}
