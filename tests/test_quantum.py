import numpy as np

from quantum_physics import (
    create_grid,
    normalize_wavefunction,
    gaussian_wavepacket,
    probability_density,
    harmonic_oscillator_potential,
    square_barrier_potential
)

from solvers import (
    evolve_wavefunction,
    solve_eigenstates
)


def test_grid_creation():

    x = create_grid(-5, 5, 501)

    assert len(x) == 501
    assert np.isclose(x[0], -5)
    assert np.isclose(x[-1], 5)


def test_wavefunction_normalization():

    x = create_grid(-10, 10, 1001)

    psi = gaussian_wavepacket(x)

    dx = x[1] - x[0]

    norm = np.sum(
        np.abs(psi) ** 2
    ) * dx

    assert np.isclose(norm, 1.0, atol=1e-10)


def test_probability_density():

    psi = np.array([
        1 + 1j,
        2 + 0j,
        0 + 2j
    ])

    density = probability_density(psi)

    assert np.allclose(
        density,
        [2, 4, 4]
    )


def test_barrier_potential():

    x = create_grid(-5, 5, 1001)

    potential = square_barrier_potential(
        x,
        height=10,
        width=2
    )

    assert np.isclose(potential[500], 10)
    assert np.isclose(potential[0], 0)


def test_harmonic_potential():

    x = np.array([-2.0, 0.0, 2.0])

    potential = harmonic_oscillator_potential(
        x,
        omega=1
    )

    assert np.allclose(
        potential,
        [2.0, 0.0, 2.0]
    )


def test_crank_nicolson_probability_conservation():

    x = create_grid(-10, 10, 801)

    psi0 = gaussian_wavepacket(
        x,
        x0=-2,
        momentum=2
    )

    potential = np.zeros_like(x)

    times, states = evolve_wavefunction(
        x,
        psi0,
        potential,
        dt=0.002,
        steps=500,
        save_every=25
    )

    dx = x[1] - x[0]

    norms = np.sum(
        np.abs(states) ** 2,
        axis=1
    ) * dx

    assert np.allclose(
        norms,
        1.0,
        atol=1e-9
    )


def test_eigenstate_normalization():

    x = create_grid(-5, 5, 801)

    potential = np.zeros_like(x)

    energies, eigenfunctions = solve_eigenstates(
        x,
        potential,
        number_of_states=4
    )

    dx = x[1] - x[0]

    for index in range(4):

        norm = np.sum(
            eigenfunctions[:, index] ** 2
        ) * dx

        assert np.isclose(
            norm,
            1.0,
            atol=1e-10
        )


def test_infinite_well_energy():

    x = create_grid(-5, 5, 1001)

    potential = np.zeros_like(x)

    energies, eigenfunctions = solve_eigenstates(
        x,
        potential,
        number_of_states=3
    )

    length = x[-1] - x[0]

    analytical_ground_energy = (
        np.pi ** 2 / (2 * length ** 2)
    )

    assert np.isclose(
        energies[0],
        analytical_ground_energy,
        rtol=0.002
    )


def test_eigenstate_orthogonality():

    x = create_grid(-5, 5, 801)

    potential = np.zeros_like(x)

    energies, eigenfunctions = solve_eigenstates(
        x,
        potential,
        number_of_states=4
    )

    dx = x[1] - x[0]

    overlap = (
        eigenfunctions.T
        @ eigenfunctions
    ) * dx

    assert np.allclose(
        overlap,
        np.eye(4),
        atol=1e-9
    )


def test_time_evolution_returns_correct_shape():

    x = create_grid(-10, 10, 401)

    psi0 = gaussian_wavepacket(x)

    potential = np.zeros_like(x)

    times, states = evolve_wavefunction(
        x,
        psi0,
        potential,
        dt=0.002,
        steps=100,
        save_every=10
    )

    assert states.shape == (11, 401)
    assert len(times) == 11


def test_wavefunction_boundaries():

    x = create_grid(-10, 10, 401)

    psi0 = gaussian_wavepacket(x)

    potential = np.zeros_like(x)

    times, states = evolve_wavefunction(
        x,
        psi0,
        potential,
        dt=0.002,
        steps=100,
        save_every=10
    )

    assert np.allclose(states[:, 0], 0)
    assert np.allclose(states[:, -1], 0)
