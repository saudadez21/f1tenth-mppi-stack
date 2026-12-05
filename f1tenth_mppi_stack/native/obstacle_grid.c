/* CPU kernels for local obstacle-grid operations. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static double clearance(const double *grid, int size, double x, double y,
                        double ox, double oy, double res, double outside)
{
    double col = floor((x - ox) / res);
    double row = floor((y - oy) / res);
    if (row >= 0 && row < size && col >= 0 && col < size)
        return grid[(int)row * size + (int)col];
    return outside;
}

/* The Python caller handles the scan-visibility branch separately. */
int f1tenth_mppi_stack_offset_costs(int rows, int count, int size, const double *path,
                 const double *nx, const double *ny, const double *offset,
                 const double *grid, double ox, double oy, double res,
                 double need, int lead, int hold_blind, double *out)
{
    uint8_t *blind = calloc((size_t)rows, sizeof(*blind));
    if (!blind)
        return 0;

    for (int i = 0; i < rows; ++i) {
        int all_blocked = 1;
        for (int k = 0; k < count; ++k) {
            double x = path[2 * i] + offset[k] * nx[i];
            double y = path[2 * i + 1] + offset[k] * ny[i];
            int blocked = !(clearance(grid, size, x, y, ox, oy, res, INFINITY) >= need);
            out[i * count + k] = blocked ? 1000.0 : 0.0;
            all_blocked = all_blocked && blocked;
        }
        blind[i] = hold_blind && all_blocked;
    }

    /* Search the nearest unblinded blocked row on either side of each row. */
    for (int k = 0; k < count; ++k) {
        int next = 0;
        int previous = -1;
        for (int i = 0; i < rows; ++i) {
            int idx = i * count + k;
            if (!blind[i] && out[idx] == 1000.0)
                previous = i;
            if (next <= i) {
                next = i + 1;
                while (next < rows && (blind[next] || out[next * count + k] == 0.0))
                    ++next;
            }
            int spread = (previous >= 0 && i - previous <= lead)
                      || (next < rows && next - i <= lead);
            out[idx] = blind[i] ? 0.0
                     : fabs(offset[k]) + ((out[idx] != 0.0 || spread) ? 1000.0 : 0.0);
        }
    }
    free(blind);
    return 1;
}

void f1tenth_mppi_stack_narrow_clearance(int rows, int count, int size, const double *path,
                      const double *nx, const double *ny, const double *bent,
                      const double *offset, const double *grid,
                      double ox, double oy, double res, double *actual, double *best)
{
    for (int i = 0; i < rows; ++i) {
        double x = path[2 * i], y = path[2 * i + 1];
        actual[i] = clearance(grid, size, x + bent[i] * nx[i], y + bent[i] * ny[i],
                              ox, oy, res, NAN);
        double max_clear = -1.0;
        for (int k = 0; k < count; ++k) {
            double distance = clearance(grid, size, x + offset[k] * nx[i],
                                        y + offset[k] * ny[i], ox, oy, res, NAN);
            max_clear = fmax(max_clear, distance);
        }
        best[i] = max_clear;
    }
}

static ptrdiff_t cell(int rows, int cols, double res, double ox, double oy,
                      double x, double y)
{
    double c = floor((x - ox) / res);
    double r = floor((y - oy) / res);
    if (r >= 0 && r < rows && c >= 0 && c < cols)
        return (ptrdiff_t)r * cols + (ptrdiff_t)c;
    return -1;
}

int f1tenth_mppi_stack_update_obstacle_memory(int rows, int cols, int beams, int step_count,
                           double res, double ox, double oy, double lx,
                           double ly, double min_range, double mem_range,
                           float wall_margin, const double *ranges,
                           const double *cos_b, const double *sin_b,
                           const double *steps, const float *wall_dist, float *mem)
{
    /* A cell gets at most one hit per scan, regardless of ray count. */
    uint8_t *hit = calloc((size_t)rows * cols, sizeof(*hit));
    if (!hit)
        return 0;

    for (int b = 0; b < beams; b += 2) {
        double range = ranges[b];
        if (!isfinite(range) || range <= min_range)
            continue;
        double reach = fmin(range, mem_range + 0.5) - 0.15;
        for (int j = 0; j < step_count && steps[j] < reach; ++j) {
            ptrdiff_t i = cell(rows, cols, res, ox, oy,
                               lx + steps[j] * cos_b[b], ly + steps[j] * sin_b[b]);
            if (i >= 0)
                mem[i] = 0.0f;
        }
    }
    for (int b = 0; b < beams; ++b) {
        double range = ranges[b];
        if (!isfinite(range) || range <= min_range || range >= mem_range)
            continue;
        ptrdiff_t i = cell(rows, cols, res, ox, oy,
                           lx + range * cos_b[b], ly + range * sin_b[b]);
        if (i >= 0 && !hit[i] && wall_dist[i] > wall_margin) {
            hit[i] = 1;
            mem[i] += 1.0f;
        }
    }
    free(hit);
    return 1;
}

void f1tenth_mppi_stack_rasterize_obstacles(int size, int map_rows, int map_cols, int beams,
                         int depth_count, const int32_t *rows, const int32_t *cols,
                         const uint8_t *wall, const float *mem, const float *wall_dist,
                         float hit_thresh, float wall_margin, double map_res,
                         double map_ox, double map_oy, double res, double gx, double gy,
                         double lx, double ly, double min_range, double max_range,
                         const double *ranges, const double *cos_b, const double *sin_b,
                         const double *depth, uint8_t *blocked)
{
    for (int r = 0; r < size; ++r) {
        for (int c = 0; c < size; ++c) {
            int mr = rows[r], mc = cols[c];
            int outside = mr < 0 || mr >= map_rows || mc < 0 || mc >= map_cols;
            ptrdiff_t idx = (ptrdiff_t)mr * map_cols + mc;
            blocked[r * size + c] = outside || wall[idx] || mem[idx] >= hit_thresh;
        }
    }
    for (int b = 0; b < beams; ++b) {
        double range = ranges[b];
        if (!isfinite(range) || range <= min_range || range >= max_range)
            continue;
        double x = lx + range * cos_b[b], y = ly + range * sin_b[b];
        ptrdiff_t map_idx = cell(map_rows, map_cols, map_res, map_ox, map_oy, x, y);
        int on_wall = map_idx >= 0 && wall_dist[map_idx] <= wall_margin;
        /* A wall return is never extruded. Off-wall returns include depth[0] == 0. */
        int count = on_wall ? depth_count > 0 : depth_count;
        for (int j = 0; j < count; ++j) {
            double d = range + depth[j];
            ptrdiff_t idx = cell(size, size, res, gx, gy,
                                 lx + d * cos_b[b], ly + d * sin_b[b]);
            if (idx >= 0)
                blocked[idx] = 1;
        }
    }
}

/* Exact Euclidean distance transform on a square binary grid. First find
 * squared vertical distances, then take the lower envelope of parabolas
 * across each row. Store the final clearances in the controller's float32 format. */
int f1tenth_mppi_stack_obstacle_distance_transform(int size, const uint8_t *blocked, double res,
                                float *out)
{
    size_t count = (size_t)size * size;
    int *vertical = malloc(count * sizeof(*vertical));
    int *columns = malloc((size_t)size * sizeof(*columns));
    double *boundary = malloc(((size_t)size + 1) * sizeof(*boundary));
    if (!vertical || !columns || !boundary) {
        free(vertical);
        free(columns);
        free(boundary);
        return 0;
    }

    int has_obstacle = 0;
    for (int c = 0; c < size; ++c) {
        int nearest = -1;
        for (int r = 0; r < size; ++r) {
            size_t i = (size_t)r * size + c;
            if (blocked[i]) {
                nearest = r;
                has_obstacle = 1;
            }
            vertical[i] = nearest < 0 ? -1 : (r - nearest) * (r - nearest);
        }
        nearest = -1;
        for (int r = size - 1; r >= 0; --r) {
            size_t i = (size_t)r * size + c;
            if (blocked[i])
                nearest = r;
            int delta = nearest - r;
            if (nearest >= 0 && (vertical[i] < 0 || delta * delta < vertical[i]))
                vertical[i] = delta * delta;
        }
    }

    for (int r = 0; r < size; ++r) {
        const int *row = vertical + (size_t)r * size;
        float *target = out + (size_t)r * size;
        if (!has_obstacle) {
            /* Match SciPy's all-free case with its implicit feature at (-1, 0). */
            for (int c = 0; c < size; ++c)
                target[c] = (float)(sqrt((double)(r + 1) * (r + 1) + (double)c * c) * res);
            continue;
        }

        int end = -1;
        for (int c = 0; c < size; ++c) {
            if (row[c] < 0)
                continue;
            double cross = -INFINITY;
            while (end >= 0) {
                int prev = columns[end];
                cross = ((row[c] + (double)c * c) - (row[prev] + (double)prev * prev))
                      / (2.0 * (c - prev));
                if (cross > boundary[end])
                    break;
                --end;
            }
            ++end;
            columns[end] = c;
            boundary[end] = end == 0 ? -INFINITY : cross;
        }
        boundary[end + 1] = INFINITY;
        int j = 0;
        for (int c = 0; c < size; ++c) {
            while (boundary[j + 1] < c)
                ++j;
            int delta = c - columns[j];
            target[c] = (float)(sqrt(row[columns[j]] + (double)delta * delta) * res);
        }
    }
    free(vertical);
    free(columns);
    free(boundary);
    return 1;
}

void f1tenth_mppi_stack_clear_scan_beams(int size, int beams, int step_count, const double *free_range,
                      const double *cos_b, const double *sin_b, const float *step,
                      double lx, double ly, double ox, double oy, double res,
                      uint8_t *free_mask)
{
    for (int b = 0; b < beams; ++b) {
        double stop = free_range[b] - 0.25 * res;
        for (int j = 0; j < step_count && step[j] < stop; ++j) {
            /* scan_to_grid uses a truncating cast, unlike map-prior rasterization. */
            double c = (lx + step[j] * cos_b[b] - ox) / res;
            double r = (ly + step[j] * sin_b[b] - oy) / res;
            if (r > -1 && r < size && c > -1 && c < size)
                free_mask[(int)r * size + (int)c] = 1;
        }
    }
}

int f1tenth_mppi_stack_first_path_hit(int returns, int points, const double *qx,
                   const double *qy, const double *path, double width)
{
    int first = -1;
    for (int r = 0; r < returns; ++r) {
        int nearest = -1;
        double distance = width;
        for (int j = 0; j < points; ++j) {
            double dx = qx[r] - path[2 * j];
            double dy = qy[r] - path[2 * j + 1];
            if (fabs(dx) >= distance || fabs(dy) >= distance)
                continue;
            double d = hypot(dx, dy);
            if (d < distance) {
                distance = d;
                nearest = j;
            }
        }
        if (nearest > 0 && (first < 0 || nearest < first))
            first = nearest;
    }
    return first;
}

void f1tenth_mppi_stack_wall_behind_returns(int rows, int cols, int rays, int step_count,
                         const float *wall_dist, const double *ranges,
                         const double *cos_b, const double *sin_b, const double *steps,
                         double res, double ox, double oy, double lx, double ly, double *out)
{
    for (int b = 0; b < rays; ++b) {
        out[b] = INFINITY;
        for (int j = 0; j < step_count; ++j) {
            if (steps[j] < ranges[b])
                continue;
            ptrdiff_t i = cell(rows, cols, res, ox, oy,
                               lx + steps[j] * cos_b[b], ly + steps[j] * sin_b[b]);
            if (i < 0 || wall_dist[i] <= 0.03) {
                out[b] = steps[j];
                break;
            }
        }
    }
}
