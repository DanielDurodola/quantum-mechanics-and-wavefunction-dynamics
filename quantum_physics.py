import numpy as np


HBAR = 1.0
MASS = 1.0


def create_grid(x_min=-12.0, x_max=12.0, points=1001):
    if points < 3:
        raise ValueError("The grid requires at least three points.")

    if x_max <= x_min:
        raise ValueError("x_max must be greater than x_min.")

    return np.linspace(x_min, x_max, points)


def normalize_wavefunction(psi, dx):
    norm = np.sqrt(np.sum(np.abs(psi) ** 2) * dx)

    if norm == 0:
        raise ValueError("Cannot normalize a zero wavefunction.")

    return psi / norm


def gaussian_wavepacket(x, x0=-6.0, momentum=4.0, sigma=0.7):
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    psi = np.exp(
        -((x - x0) ** 2) / (4.0 * sigma ** 2)
        + 1j * momentum * x
    )

    dx = x[1] - x[0]

    return normalize_wavefunction(psi, dx)


def probability_density(psi):
    return np.abs(psi) ** 2


def expectation_value(psi, operator_values, dx):
    density = probability_density(psi)

    return np.sum(
        density * operator_values
    ) * dx


def infinite_well_potential(x):
    return np.zeros_like(x, dtype=float)


def harmonic_oscillator_potential(x, omega=1.0):
    if omega <= 0:
        raise ValueError("omega must be positive.")

    return 0.5 * MASS * omega ** 2 * x ** 2


def square_barrier_potential(x, height=12.0, width=1.2):
    if height < 0:
        raise ValueError("Barrier height cannot be negative.")

    if width <= 0:
        raise ValueError("Barrier width must be positive.")

    return np.where(
        np.abs(x) <= width / 2.0,
        height,
        0.0
    )


def probability_inside_region(x, psi, x_min, x_max):
    dx = x[1] - x[0]

    mask = (
        (x >= x_min)
        & (x <= x_max)
    )

    return np.sum(
        probability_density(psi)[mask]
    ) * dx


def probability_current(x, psi):
    dx = x[1] - x[0]

    derivative = np.gradient(
        psi,
        dx,
        edge_order=2
    )

    return np.imag(
        np.conjugate(psi) * derivative
    ) / MASS
