// Dependency-based exact direct method for a prescribed set of reactions.
// Rebuild sums from both children after a change. Incrementing a large total
// by a small difference can lose the slower clocks after a fast reaction.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>
using std::vector;
using I = int64_t;

extern "C" int jump(int ns, int nr, int count, double seconds, I *n, const double *k, const I *react,
                    const I *sub, const I *net, const double *draws, double *clock, double *waits,
                    int32_t *ids) {
    try {
        if (ns < 1 || nr < 1 || count < 1 || ns > 10000 || nr > 100000)
            return -1;
        int base = 1;
        while (base < nr)
            base *= 2;
        vector<double> tree(2 * base, 0.);
        vector<vector<int>> needs(ns);
        vector<vector<std::pair<int, int>>> delta(nr);
        auto propensity = [&](int id) {
            double a = k[id];
            for (int t = id; t < 3 * nr; t += nr) {
                I i = react[t];
                if (i >= 0)
                    a *= double(std::max<I>(0, n[i] - sub[t]));
            }
            return a;
        };
        for (int j = 0; j < nr; j++) {
            for (int t = j; t < 3 * nr; t += nr) {
                if (react[t] < -1 || react[t] >= ns || sub[t] < 0 || sub[t] > 2)
                    return -1;
                if (react[t] >= 0 && !sub[t] && k[j] > 0.)
                    needs[react[t]].push_back(j);
            }
            for (int i = 0; i < ns; i++) {
                auto d = net[j * ns + i];
                if (d)
                    delta[j].emplace_back(i, int(d));
            }
            tree[base + j] = propensity(j);
        }
        for (int j = base - 1; j; j--)
            tree[j] = tree[2 * j] + tree[2 * j + 1];
        vector<int> last(nr, -1);
        for (int step = 0; step < count; step++) {
            double total = tree[1];
            if (total == 0.)
                return step;
            if (!std::isfinite(total) || total < 0.)
                return -1;
            double dt = -std::log1p(-draws[2 * step]) / total;
            double y = dt - clock[1], end = clock[0] + y;
            if (end > seconds)
                return step;
            if (!(dt > 0.))
                return -1;
            clock[1] = (end - clock[0]) - y;
            clock[0] = end;
            double u = std::min(total * draws[2 * step + 1], std::nextafter(total, 0.));
            int j = 1;
            while (j < base) {
                j *= 2;
                if (u >= tree[j] && tree[j + 1] > 0.) {
                    u -= tree[j];
                    j++;
                }
            }
            if (j - base >= nr || !(tree[j] > 0.))
                return -1;
            j -= base;
            for (auto [s, d] : delta[j]) {
                n[s] += d;
                if (n[s] < 0)
                    return -1;
            }
            for (auto [s, d] : delta[j]) {
                for (int q : needs[s]) {
                    if (last[q] == step)
                        continue;
                    last[q] = step;
                    int v = base + q;
                    double updated = propensity(q);
                    if (updated == tree[v])
                        continue;
                    tree[v] = updated;
                    while ((v /= 2)) {
                        const double sum = tree[2 * v] + tree[2 * v + 1];
                        if (sum == tree[v])
                            break;
                        tree[v] = sum;
                    }
                }
            }
            waits[step] = dt;
            ids[step] = j;
        }
        return count;
    } catch (...) {
        return -1;
    }
}
