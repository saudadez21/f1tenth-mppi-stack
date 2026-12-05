#include <math.h>
#include <stddef.h>

typedef struct {
    double dt, wheelbase, max_speed;
    double position, heading, speed;
    double acceleration, steering, acceleration_change, steering_change, terminal;
} RolloutConfig;

void f1tenth_mppi_stack_rollout_costs(size_t samples, size_t horizon, const double state[4],
                                      const double *controls, const double *reference,
                                      const double previous[2], const RolloutConfig *cfg,
                                      double *scores)
{
    for (size_t sample = 0; sample < samples; ++sample) {
        double x = state[0], y = state[1], yaw = state[2], speed = state[3];
        double last_accel = previous[0], last_steer = previous[1];
        double score = 0.0, tracking = 0.0;

        for (size_t k = 0; k < horizon; ++k) {
            const double *action = controls + 2 * (sample * horizon + k);
            const double *goal = reference + 4 * k;
            double accel = action[0], steer = action[1];
            x += cfg->dt * speed * cos(yaw);
            y += cfg->dt * speed * sin(yaw);
            yaw += cfg->dt * speed * tan(steer) / cfg->wheelbase;
            speed += cfg->dt * accel;
            speed = fmin(fmax(speed, 0.0), cfg->max_speed);
            double dx = x - goal[0], dy = y - goal[1], angle = yaw - goal[2];
            double heading = atan2(sin(angle), cos(angle));
            double dv = speed - goal[3];
            double da = accel - last_accel, ds = steer - last_steer;
            tracking = cfg->position * (dx * dx + dy * dy)
                     + cfg->heading * (heading * heading) + cfg->speed * (dv * dv);
            score += tracking + cfg->acceleration * (accel * accel)
                   + cfg->steering * (steer * steer)
                   + cfg->acceleration_change * (da * da)
                   + cfg->steering_change * (ds * ds);
            last_accel = accel;
            last_steer = steer;
        }
        scores[sample] = score + cfg->terminal * tracking;
    }
}
