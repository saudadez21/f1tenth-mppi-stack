/* Native kernel for the curvature-constrained detour recurrence. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline double curvature_penalty(double kappa, double left, double right, double weight)
{
    if (left > 0.0 && right > 0.0) {
        if (kappa > left)
            return weight * (1.0 + (kappa - left) / left);
        if (kappa < -right)
            return weight * (1.0 + (-kappa - right) / right);
        return 0.0;
    }

    /* Preserve the original arithmetic for zero or degenerate limits. */
    double excess = fmax(kappa - left, 0.0) / left
                  + fmax(-kappa - right, 0.0) / right;
    return excess > 0.0 ? weight * (1.0 + excess) : 0.0;
}

static double curvature_cost(double ax, double ay, double bx, double by,
                             double cx, double cy, double ab, double bc, double ac,
                             double left, double right, int gentle,
                             double gentle_left, double gentle_right)
{
    double cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    double kappa = 2.0 * cross / (ab * bc * ac + 1e-9);
    double hard = curvature_penalty(kappa, left, right, 1000.0);
    if (hard > 0.0 || !gentle)
        return hard;
    return curvature_penalty(kappa, gentle_left, gentle_right, 20.0);
}

double f1tenth_mppi_stack_detour_dp(int station_count, int k_count, int fine_count, int start,
                 const int64_t *stations, const double *offsets,
                 const double *node, const double *sx, const double *sy,
                 const double *left, const double *right,
                 const double *gentle_left, const double *gentle_right,
                 int gentle, double back_x, double back_y, double ds,
                 double fine_step, double max_offset, double max_slope,
                 double smooth, int32_t *choices)
{
    const double inf = 1e12;
    int pairs = k_count * k_count;
    double prev[pairs], next[pairs], edge[pairs];
    double dist_prev[pairs], dist_next[pairs], dist_span[pairs];
    int *back = malloc((size_t)station_count * pairs * sizeof(*back));
    if (back == NULL)
        return NAN;

    for (int j = 0; j < station_count - 1; ++j) {
        int lo = (int)stations[j], hi = (int)stations[j + 1];
        const double *x = sx + j * k_count, *y = sy + j * k_count;
        const double *cx = x + k_count, *cy = y + k_count;
        for (int k = 0; k < k_count; ++k) {
            for (int kn = 0; kn < k_count; ++kn) {
                int idx = k * k_count + kn;
                double diff = offsets[kn] - offsets[k];
                double cost = smooth * fabs(diff)
                            + (fabs(diff) > max_slope * (hi - lo) * ds + 1e-9 ? inf : 0.0);
                for (int m = lo + 1; m <= hi; ++m) {
                    double offset = offsets[k] + diff * (m - lo) / (hi - lo);
                    int fine = (int)nearbyint((offset + max_offset) / fine_step);
                    if (fine < 0)
                        fine = 0;
                    if (fine >= fine_count)
                        fine = fine_count - 1;
                    cost += node[m * fine_count + fine];
                }
                edge[idx] = cost;
                dist_next[idx] = hypot(cx[kn] - x[k], cy[kn] - y[k]);
            }
        }

        if (j == 0) {
            for (int i = 0; i < pairs; ++i)
                prev[i] = inf;
            double ab = hypot(x[start] - back_x, y[start] - back_y);
            for (int kn = 0; kn < k_count; ++kn) {
                int idx = start * k_count + kn;
                prev[idx] = edge[idx] + curvature_cost(
                    back_x, back_y, x[start], y[start], cx[kn], cy[kn],
                    ab, dist_next[idx], hypot(cx[kn] - back_x, cy[kn] - back_y),
                    left[j], right[j], gentle,
                    gentle_left[j], gentle_right[j]);
            }
        } else {
            const double *ax = x - k_count, *ay = y - k_count;
            for (int kp = 0; kp < k_count; ++kp)
                for (int kn = 0; kn < k_count; ++kn)
                    dist_span[kp * k_count + kn] = hypot(cx[kn] - ax[kp], cy[kn] - ay[kp]);
            for (int k = 0; k < k_count; ++k) {
                for (int kn = 0; kn < k_count; ++kn) {
                    int idx = k * k_count + kn;
                    double best = INFINITY;
                    int best_prev = 0;
                    for (int kp = 0; kp < k_count; ++kp) {
                        int pi = kp * k_count + k;
                        double previous = prev[pi];
                        /* Curvature only adds cost; ties keep the earlier state. */
                        if (previous >= best)
                            continue;
                        double cost = previous + curvature_cost(
                            ax[kp], ay[kp], x[k], y[k], cx[kn], cy[kn],
                            dist_prev[pi], dist_next[idx], dist_span[kp * k_count + kn],
                            left[j], right[j],
                            gentle, gentle_left[j], gentle_right[j]);
                        if (cost < best) {
                            best = cost;
                            best_prev = kp;
                        }
                    }
                    next[idx] = best + edge[idx];
                    back[j * pairs + idx] = best_prev;
                }
            }
            for (int i = 0; i < pairs; ++i)
                prev[i] = next[i];
        }
        for (int i = 0; i < pairs; ++i)
            dist_prev[i] = dist_next[i];
    }

    int best_idx = 0;
    for (int i = 1; i < pairs; ++i) {
        if (prev[i] < prev[best_idx])
            best_idx = i;
    }
    choices[station_count - 2] = best_idx / k_count;
    choices[station_count - 1] = best_idx % k_count;
    for (int j = station_count - 2; j >= 1; --j) {
        int idx = choices[j] * k_count + choices[j + 1];
        choices[j - 1] = back[j * pairs + idx];
    }
    free(back);
    return prev[best_idx];
}
