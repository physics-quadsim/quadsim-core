"""Сравнение точности Эйлера и RK4 с эталоном SciPy (без контакта с землёй)."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from quadsim_core import DroneParams, State, step
from quadsim_core.dynamics import derivative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    params = DroneParams(ground=False)
    initial = State(
        pos=np.array([0.0, 0.0, 20.0]),
        vel=np.array([1.0, 0.0, 0.0]),
        omega=np.array([1.0, -0.5, 0.3]),
    )
    thrust = params.hover_thrust + np.array([0.2, -0.1, 0.05, 0.0])
    wind = np.zeros(3)
    duration = 1.0
    reference = solve_ivp(
        lambda t, x: derivative(x, params, thrust, wind),
        (0.0, duration),
        initial.to_vector(),
        rtol=1e-13,
        atol=1e-14,
        method="DOP853",
    )
    if not reference.success:
        raise RuntimeError(reference.message)
    exact = reference.y[:, -1].copy()
    exact[6:10] /= np.linalg.norm(exact[6:10])
    steps = duration / np.array([10, 20, 40, 80, 160, 320])
    errors = {}
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, label, order in [("euler", "Эйлер", 1), ("rk4", "RK4", 4)]:
        values = []
        for dt in steps:
            state = initial.copy()
            for _ in range(round(duration / dt)):
                state = step(state, params, thrust, wind, dt, method)
            vector = state.to_vector()
            if np.dot(vector[6:10], exact[6:10]) < 0:
                vector[6:10] *= -1
            values.append(np.linalg.norm(vector - exact))
        errors[method] = np.array(values)
        slope = np.polyfit(np.log(steps), np.log(values), 1)[0]
        print(f"{label}: наклон {slope:.4f} (теория {order})")
        (line,) = ax.loglog(steps, values, "o-", label=f"{label}: p = {slope:.2f}")
        ax.loglog(
            steps,
            values[-1] * (steps / steps[-1]) ** order,
            "--",
            color=line.get_color(),
            alpha=0.5,
            label=f"~ h^{order}",
        )

    ax.set_xlabel("Шаг интегрирования h, с")
    ax.set_ylabel("Норма ошибки вектора состояния (численно)")
    ax.set_title("Сходимость численных методов при t = 1 с")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "convergence.png", dpi=200)
    plt.close(fig)
    with (args.output / "convergence.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dt", "euler_error", "rk4_error"])
        writer.writerows(zip(steps, errors["euler"], errors["rk4"], strict=True))


if __name__ == "__main__":
    main()
