import numpy as np

from scipy.linalg import solve_banded, eigh_tridiagonal

from quantum_physics import normalize_wavefunction


def evolve_wavefunction(
    x,
    initial_wavefunction,
    potential,
    dt=0.002,
    steps=1800,
    save_every=20
):
    if dt <= 0:
        raise ValueError("Time step must be positive.")

    if steps < 1:
        raise ValueError("Steps must be positive.")

    if save_every < 1:
        raise ValueError("save_every must be positive.")

    if len(x) != len(initial_wavefunction):
        raise ValueError("Grid and wavefunction sizes must match.")

    if len(x) != len(potential):
        raise ValueError("Grid and potential sizes must match.")

    if not np.all(np.isfinite(potential)):
        raise ValueError("Potential must contain finite values.")

    dx = x[1] - x[0]

    if not np.allclose(np.diff(x), dx):
        raise ValueError("The spatial grid must be uniform.")

    psi = np.asarray(
        initial_wavefunction,
        dtype=np.complex128
    ).copy()

    potential = np.asarray(
        potential,
        dtype=float
    )

    psi = normalize_wavefunction(psi, dx)

    psi[0] = 0.0
    psi[-1] = 0.0

    psi = normalize_wavefunction(psi, dx)

    interior_potential = potential[1:-1]

    diagonal_h = (
        1.0 / dx ** 2
        + interior_potential
    )

    off_diagonal_h = np.full(
        len(diagonal_h) - 1,
        -1.0 / (2.0 * dx ** 2)
    )

    diagonal_a = (
        1.0
        + 0.5j * dt * diagonal_h
    )

    off_diagonal_a = (
        0.5j * dt * off_diagonal_h
    )

    diagonal_b = (
        1.0
        - 0.5j * dt * diagonal_h
    )

    off_diagonal_b = (
        -0.5j * dt * off_diagonal_h
    )

    bands = np.zeros(
        (3, len(diagonal_a)),
        dtype=np.complex128
    )

    bands[0, 1:] = off_diagonal_a
    bands[1, :] = diagonal_a
    bands[2, :-1] = off_diagonal_a

    saved_states = [psi.copy()]
    saved_times = [0.0]

    for step in range(1, steps + 1):

        interior = psi[1:-1]

        rhs = (
            diagonal_b * interior
            + off_diagonal_b * np.concatenate(
                ([0.0], interior[:-1])
            )
            + off_diagonal_b * np.concatenate(
                (interior[1:], [0.0])
            )
        )

        next_interior = solve_banded(
            (1, 1),
            bands,
            rhs,
            overwrite_ab=False,
            overwrite_b=False,
            check_finite=False
        )

        psi_next = np.zeros_like(psi)

        psi_next[1:-1] = next_interior

        psi = psi_next

        if step % save_every == 0 or step == steps:

            saved_states.append(
                psi.copy()
            )

            saved_times.append(
                step * dt
            )

    return (
        np.asarray(saved_times),
        np.asarray(saved_states)
    )


def solve_eigenstates(
    x,
    potential,
    number_of_states=5
):
    if len(x) != len(potential):
        raise ValueError("Grid and potential sizes must match.")

    if number_of_states < 1:
        raise ValueError("At least one eigenstate is required.")

    dx = x[1] - x[0]

    if not np.allclose(np.diff(x), dx):
        raise ValueError("The spatial grid must be uniform.")

    potential = np.asarray(
        potential,
        dtype=float
    )

    if not np.all(np.isfinite(potential)):
        raise ValueError("Potential must contain finite values.")

    interior_potential = potential[1:-1]

    diagonal = (
        1.0 / dx ** 2
        + interior_potential
    )

    off_diagonal = np.full(
        len(diagonal) - 1,
        -1.0 / (2.0 * dx ** 2)
    )

    number_of_states = min(
        number_of_states,
        len(diagonal)
    )

    energies, eigenvectors = eigh_tridiagonal(
        diagonal,
        off_diagonal,
        select="i",
        select_range=(0, number_of_states - 1)
    )

    eigenfunctions = np.zeros(
        (
            len(x),
            number_of_states
        ),
        dtype=float
    )

    eigenfunctions[1:-1, :] = eigenvectors

    for index in range(number_of_states):

        norm = np.sqrt(
            np.sum(
                eigenfunctions[:, index] ** 2
            ) * dx
        )

        eigenfunctions[:, index] /= norm

    return energies, eigenfunctions
