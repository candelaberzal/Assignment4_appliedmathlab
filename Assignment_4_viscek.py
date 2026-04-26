import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import scipy.spatial
from matplotlib.patches import Circle


# ==========================================================
# INITIALIZATION
# ==========================================================

def initialize_particles(num_boids: int, box_size: float):
    theta = np.random.uniform(0, 2 * np.pi, num_boids)
    xy = np.random.uniform(0, box_size, (2, num_boids))
    return xy, theta


# ==========================================================
# VICSEK EQUATIONS (Periodic Boundaries)
# ==========================================================

def vicsek_equations(
    xy,
    theta,
    noise=0.1,
    box_size=25,
    dt=1,
    radius_interaction=1,
    v0=0.03,
):

    # --- Compute neighbors ---
    d_matrix = scipy.spatial.distance.pdist(xy.T)
    d_matrix = scipy.spatial.distance.squareform(d_matrix)
    neighbors = d_matrix <= radius_interaction

    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    sum_sin = neighbors @ sin_theta
    sum_cos = neighbors @ cos_theta
    count = neighbors.sum(axis=1)

    mean_sin = sum_sin / count
    mean_cos = sum_cos / count

    theta_avg = np.arctan2(mean_sin, mean_cos)

    # --- Add noise ---
    theta_new = theta_avg + noise * (np.random.rand(len(theta)) - 0.5)
    theta_new = np.mod(theta_new, 2 * np.pi)

    # --- Update positions ---
    v = v0 * np.array([np.cos(theta_new), np.sin(theta_new)])
    xy_new = xy + dt * v

    # -----------------------------------------------------
    # Experimental: Reflective Boundary Conditions (disabled)
    # -----------------------------------------------------
    # The following implementation was tested during development.
    # It reflects particles when they cross the domain boundary.
    # However, it produced artificial clustering at the borders
    # due to repeated triggering of the boundary condition.
    #
    # for i in range(2):
    #     mask_low = xy_new[i] < 0
    #     mask_high = xy_new[i] > box_size
    #
    #     xy_new[i, mask_low] = -xy_new[i, mask_low]
    #     xy_new[i, mask_high] = 2 * box_size - xy_new[i, mask_high]
    #
    #     theta_new[mask_low | mask_high] = np.pi - theta_new[mask_low | mask_high]
    #
    # Final implementation uses periodic boundaries:
    xy_new = np.mod(xy_new, box_size)

    return xy_new, theta_new


# ==========================================================
# ORDER PARAMETER
# ==========================================================

def vicsek_order_parameter(theta, v0):
    vx = v0 * np.cos(theta)
    vy = v0 * np.sin(theta)
    avg_vx = np.mean(vx)
    avg_vy = np.mean(vy)
    return np.sqrt(avg_vx**2 + avg_vy**2) / v0


# ==========================================================
# PREDATOR SIMULATION
# ==========================================================

def run_simulation(dt=1):

    # ---------------- PARAMETERS ----------------
    num_boids = 300
    noise_eta = 0.3
    box_size = 25
    radius_interaction = 1
    v0 = 0.05

    predator_radius = 3.0
    predator_speed = 0.2
    predator_strength = 2.0

    ORDER_WINDOW = 2000
    TAIL_LEN = 15

    # ---------------- INITIALIZE ----------------
    xy, theta = initialize_particles(num_boids, box_size)
    predator_pos = np.array([box_size / 2, box_size / 2])

    ls_order_param = [0] * ORDER_WINDOW

    fig, (ax_plane, ax_order) = plt.subplots(1, 2, figsize=(12, 6))

    xy_tail = np.repeat(xy[:, :, np.newaxis], TAIL_LEN, axis=2)

    (plt_particles,) = ax_plane.plot(
        xy_tail[0].flatten(),
        xy_tail[1].flatten(),
        linestyle="",
        marker=".",
        markersize=2,
        color="grey",
    )

    (plt_current,) = ax_plane.plot(
        xy[0], xy[1],
        linestyle="",
        marker="o",
        markersize=3,
        color="black"
    )

    #predator_patch = Circle(predator_pos, predator_radius,
                           # color="red", alpha=0.3)
    #ax_plane.add_patch(predator_patch)

    ax_plane.set_xlim(0, box_size)
    ax_plane.set_ylim(0, box_size)
    ax_plane.set_aspect("equal")
    ax_plane.set_title("Vicsek Model with Predator")

    (line_order,) = ax_order.plot([], [])
    ax_order.set_xlim(0, ORDER_WINDOW)
    ax_order.set_ylim(0, 1)
    ax_order.set_title("Order Parameter")
    ax_order.grid(True)

    # ---------------- UPDATE FUNCTION ----------------
    def update(frame):
        nonlocal xy, theta, predator_pos, xy_tail, ls_order_param

        # ---- Alignment ----
        d_matrix = scipy.spatial.distance.pdist(xy.T)
        d_matrix = scipy.spatial.distance.squareform(d_matrix)
        neighbors = d_matrix <= radius_interaction

        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)

        sum_sin = neighbors @ sin_theta
        sum_cos = neighbors @ cos_theta
        count = neighbors.sum(axis=1)

        mean_sin = sum_sin / count
        mean_cos = sum_cos / count
        theta_align = np.arctan2(mean_sin, mean_cos)

        # ---- Predator avoidance ----
        d_pred = xy - predator_pos[:, np.newaxis]
        dist_pred = np.linalg.norm(d_pred, axis=0)
        avoid_mask = dist_pred < predator_radius

        theta_avoid = np.arctan2(d_pred[1], d_pred[0])

        theta_new = theta_align.copy()

        theta_new[avoid_mask] = np.arctan2(
            np.sin(theta_align[avoid_mask]) +
            predator_strength * np.sin(theta_avoid[avoid_mask]),
            np.cos(theta_align[avoid_mask]) +
            predator_strength * np.cos(theta_avoid[avoid_mask]),
        )

        theta_new += noise_eta * (np.random.rand(num_boids) - 0.5)
        theta = np.mod(theta_new, 2 * np.pi)

        # ---- Move particles ----
        v = v0 * np.array([np.cos(theta), np.sin(theta)])
        xy += dt * v
        xy = np.mod(xy, box_size)

        # ---- Move predator ----
        predator_angle = np.random.uniform(0, 2 * np.pi)
        predator_pos += predator_speed * np.array(
            [np.cos(predator_angle), np.sin(predator_angle)]
        )
        predator_pos[:] = np.mod(predator_pos, box_size)

        predator_patch.center = predator_pos

        # ---- Update tails ----
        xy_tail[:] = np.roll(xy_tail, -1, axis=2)
        xy_tail[:, :, -1] = xy

        plt_particles.set_data(xy_tail[0].flatten(),
                               xy_tail[1].flatten())
        plt_current.set_data(xy[0], xy[1])

        # ---- Order parameter ----
        ls_order_param.append(vicsek_order_parameter(theta, v0))
        ls_order_param = ls_order_param[-ORDER_WINDOW:]

        line_order.set_data(range(len(ls_order_param)),
                            ls_order_param)

        return plt_particles, plt_current, predator_patch, line_order

    ani = animation.FuncAnimation(fig, update, interval=30, blit=True)

    plt.tight_layout()
    plt.show()


# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":
    run_simulation()