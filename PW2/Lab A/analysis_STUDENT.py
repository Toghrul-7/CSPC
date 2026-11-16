"""
PW2 Lab A -- Motion from tracking data.

Read noisy free-fall position measurements, then:
  - differentiate once  -> velocity
  - differentiate twice -> acceleration (should be ~ constant -g, but noisy!)
  - integrate the acceleration back up -> recover velocity and position

Complete the TODOs. Run:  python analysis_STUDENT.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

# TODO 1: read freefall.csv into arrays t and y
#         (hint: np.loadtxt with a comma delimiter, skipping the header)
data = np.loadtxt("freefall.csv", delimiter=",", skiprows=1)
t = data[:, 0]
y = data[:, 1]

# TODO 2: compute velocity v = derivative of y w.r.t. t   (np.gradient)
#         and acceleration a = derivative of v w.r.t. t    (np.gradient again)
#         Print the mean acceleration. Is it close to -9.81? Is it noisy?
v = np.gradient(y, t)
a = np.gradient(v, t)

print(f"Mean acceleration: {a.mean():.2f} m/s^2")
print(f"Acceleration standard deviation (noise): {a.std():.2f}")

# TODO 3: integrate a back up to recover velocity and position
#         (hint: cumulative_trapezoid(a, t, initial=0) + v[0], then again)
v_rec = cumulative_trapezoid(a, t, initial=0) + v[0]
y_rec = cumulative_trapezoid(v_rec, t, initial=0) + y[0]

max_diff = np.max(np.abs(y - y_rec))
print(f"Max difference between original and recovered position: {max_diff:.4f} m")

# TODO 4: make a figure with 3 stacked panels: position, velocity, acceleration
#         vs time. Mark the true -9.81 line on the acceleration panel.
#         Save it as motion.png
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(8, 10))

# Position panel
ax1.plot(t, y, label="Position", color="blue")
ax1.set_ylabel("Position (m)")
ax1.legend()

# Velocity panel
ax2.plot(t, v, label="Velocity", color="orange")
ax2.set_ylabel("Velocity (m/s)")
ax2.legend()

# Acceleration panel
ax3.plot(t, a, label="Acceleration", color="green")
ax3.axhline(-9.81, color="red", linestyle="--", label="g (-9.81 m/s^2)")
ax3.set_ylabel("Acceleration (m/s^2)")
ax3.set_xlabel("Time (s)")
ax3.legend()

plt.tight_layout()
plt.savefig("motion.png")
print("Figure saved as motion.png")

# ==========================================
# Bonus: 2D Tracked Trajectory (trajectory.csv)
# ==========================================
try:
    traj_data = np.loadtxt("trajectory.csv", delimiter=",", skiprows=1)
    t_traj = traj_data[:, 0]
    x_traj = traj_data[:, 1]
    y_traj = traj_data[:, 2]

    v_x = np.gradient(x_traj, t_traj)
    v_y = np.gradient(y_traj, t_traj)
    speed = np.sqrt(v_x**2 + v_y**2)

    fig_bonus, (ax_path, ax_speed) = plt.subplots(2, 1, figsize=(8, 8))

    ax_path.plot(x_traj, y_traj, color="purple")
    ax_path.set_title("Tracked Trajectory (X vs Y)")
    ax_path.set_xlabel("X Position")
    ax_path.set_ylabel("Y Position")

    ax_speed.plot(t_traj, speed, color="brown")
    ax_speed.set_title("Speed over Time")
    ax_speed.set_xlabel("Time (s)")
    ax_speed.set_ylabel("Speed (m/s)")

    plt.tight_layout()
    plt.savefig("trajectory_bonus.png")
    print("Bonus figure saved as trajectory_bonus.png")
except Exception as e:
    pass