import numpy as np
import matplotlib.pyplot as plt


def plot_wavefunction(x, psi, time=0.0):

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        x,
        np.real(psi),
        label="Real part"
    )

    ax.plot(
        x,
        np.imag(psi),
        label="Imaginary part"
    )

    ax.set_xlabel("Position")
    ax.set_ylabel("Wavefunction amplitude")

    ax.set_title(
        f"Quantum Wavefunction at t = {time:.3f}"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    return fig


def plot_probability_density(x, psi, potential=None):

    fig, ax = plt.subplots(figsize=(10, 5))

    density = np.abs(psi) ** 2

    ax.plot(
        x,
        density,
        label="Probability density"
    )

    if potential is not None:

        scaled_potential = potential.copy()

        if np.max(scaled_potential) > 0:

            scaled_potential = (
                scaled_potential
                / np.max(scaled_potential)
                * np.max(density)
            )

        ax.plot(
            x,
            scaled_potential,
            linestyle="--",
            label="Scaled potential"
        )

    ax.set_xlabel("Position")
    ax.set_ylabel("Probability density")

    ax.set_title("Quantum Probability Density")

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    return fig


def plot_tunneling(x, psi, potential):

    fig, ax = plt.subplots(figsize=(10, 5))

    density = np.abs(psi) ** 2

    ax.plot(
        x,
        density,
        label="Probability density"
    )

    potential_scale = (
        np.max(density) / np.max(potential)
        if np.max(potential) > 0
        else 1.0
    )

    ax.plot(
        x,
        potential * potential_scale,
        linestyle="--",
        label="Scaled potential barrier"
    )

    ax.axvline(
        0,
        linestyle=":",
        alpha=0.5
    )

    ax.set_xlabel("Position")
    ax.set_ylabel("Probability density")

    ax.set_title("Quantum Tunnelling Through a Potential Barrier")

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    return fig


def plot_eigenstates(x, energies, eigenfunctions, potential):

    fig, ax = plt.subplots(figsize=(10, 7))

    potential_scale = (
        np.max(energies) / np.max(potential)
        if np.max(potential) > 0
        else 1.0
    )

    ax.plot(
        x,
        potential * potential_scale,
        color="black",
        linestyle="--",
        label="Scaled potential"
    )

    for index, energy in enumerate(energies):

        state = eigenfunctions[:, index]

        ax.plot(
            x,
            state + energy,
            label=f"n={index}, E={energy:.3f}"
        )

        ax.axhline(
            energy,
            linestyle=":",
            alpha=0.2
        )

    ax.set_xlabel("Position")
    ax.set_ylabel("Energy and shifted wavefunction")

    ax.set_title("Quantum Energy Eigenstates")

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    return fig


def plot_energy_spectrum(energies):

    fig, ax = plt.subplots(figsize=(8, 5))

    for index, energy in enumerate(energies):

        ax.hlines(
            energy,
            0,
            1,
            linewidth=2
        )

        ax.text(
            1.05,
            energy,
            f"E{index} = {energy:.4f}"
        )

    ax.set_xlim(0, 1.8)

    ax.set_xticks([])

    ax.set_ylabel("Energy")

    ax.set_title("Quantized Energy Spectrum")

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    return fig
