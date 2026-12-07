from io import BytesIO

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from quantum_physics import (
    create_grid,
    gaussian_wavepacket,
    infinite_well_potential,
    harmonic_oscillator_potential,
    square_barrier_potential,
    probability_density,
    probability_inside_region
)

from solvers import (
    evolve_wavefunction,
    solve_eigenstates
)

from visualization import (
    plot_wavefunction,
    plot_probability_density,
    plot_tunneling,
    plot_eigenstates,
    plot_energy_spectrum
)


def fig_to_bytes(fig):

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=300,
        bbox_inches="tight"
    )

    buffer.seek(0)

    return buffer.getvalue()


st.set_page_config(
    page_title="Quantum Mechanics and Wavefunction Dynamics",
    page_icon="⚛️",
    layout="wide"
)


st.title(
    "Quantum Mechanics and Wavefunction Dynamics"
)

st.markdown(
    """
    An interactive computational framework for exploring
    quantum wavefunctions, probability distributions,
    quantum tunnelling and energy quantization.
    """
)


st.sidebar.header("Simulation Configuration")


simulation_type = st.sidebar.selectbox(
    "Quantum system",
    [
        "Quantum Tunnelling",
        "Free Gaussian Wavepacket",
        "Harmonic Oscillator",
        "Infinite Potential Well"
    ]
)


points = st.sidebar.select_slider(
    "Spatial grid resolution",
    options=[401, 601, 801, 1001, 1201],
    value=1001
)


time_step = st.sidebar.select_slider(
    "Time step",
    options=[0.001, 0.002, 0.003, 0.005],
    value=0.002
)


total_steps = st.sidebar.slider(
    "Evolution steps",
    min_value=200,
    max_value=3000,
    value=1800,
    step=100
)


save_interval = st.sidebar.slider(
    "Frame saving interval",
    min_value=5,
    max_value=100,
    value=20
)


st.sidebar.divider()


if simulation_type == "Quantum Tunnelling":

    barrier_height = st.sidebar.slider(
        "Barrier height",
        5.0,
        25.0,
        12.0,
        0.5
    )

    barrier_width = st.sidebar.slider(
        "Barrier width",
        0.5,
        3.0,
        1.2,
        0.1
    )

    x_min, x_max = -12.0, 12.0
    x0 = -6.0
    momentum = 4.0

elif simulation_type == "Free Gaussian Wavepacket":

    x_min, x_max = -12.0, 12.0

    x0 = st.sidebar.slider(
        "Initial packet position",
        -8.0,
        0.0,
        -5.0,
        0.5
    )

    momentum = st.sidebar.slider(
        "Initial momentum",
        0.5,
        6.0,
        3.0,
        0.1
    )

elif simulation_type == "Harmonic Oscillator":

    omega = st.sidebar.slider(
        "Oscillator frequency",
        0.5,
        2.0,
        1.0,
        0.1
    )

    x_min, x_max = -8.0, 8.0
    x0 = -2.0
    momentum = 1.5

else:

    x_min, x_max = -5.0, 5.0
    x0 = -2.0
    momentum = 2.0


if st.sidebar.button(
    "Run Quantum Simulation",
    type="primary"
):

    x = create_grid(
        x_min,
        x_max,
        points
    )

    if simulation_type == "Quantum Tunnelling":

        potential = square_barrier_potential(
            x,
            barrier_height,
            barrier_width
        )

    elif simulation_type == "Harmonic Oscillator":

        potential = harmonic_oscillator_potential(
            x,
            omega
        )

    else:

        potential = infinite_well_potential(x)

    initial_wavefunction = gaussian_wavepacket(
        x,
        x0=x0,
        momentum=momentum,
        sigma=0.7
    )

    times, states = evolve_wavefunction(
        x,
        initial_wavefunction,
        potential,
        dt=time_step,
        steps=total_steps,
        save_every=save_interval
    )

    st.session_state["simulation"] = {
        "x": x,
        "potential": potential,
        "times": times,
        "states": states,
        "simulation_type": simulation_type
    }

    st.session_state["simulation_config"] = {
        "time_step": time_step,
        "steps": total_steps,
        "save_interval": save_interval
    }


if "simulation" not in st.session_state:

    st.info(
        "Configure your quantum system and click "
        "'Run Quantum Simulation' to begin."
    )

    st.stop()


simulation = st.session_state["simulation"]

x = simulation["x"]
potential = simulation["potential"]
times = simulation["times"]
states = simulation["states"]

simulation_type = simulation["simulation_type"]


st.divider()


initial_norm = np.sum(
    np.abs(states[0]) ** 2
) * (x[1] - x[0])

final_norm = np.sum(
    np.abs(states[-1]) ** 2
) * (x[1] - x[0])

norm_error = abs(
    final_norm - initial_norm
)


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Spatial Grid Points",
    len(x)
)

c2.metric(
    "Evolution Frames",
    len(times)
)

c3.metric(
    "Final Simulation Time",
    f"{times[-1]:.3f}"
)

c4.metric(
    "Final Norm Error",
    f"{norm_error:.2e}"
)


st.divider()


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Wavefunction Evolution",
        "Probability Density",
        "Quantum Tunnelling",
        "Energy Eigenstates",
        "Numerical Data"
    ]
)


with tab1:

    st.subheader("Time-Dependent Wavefunction")

    frame = st.slider(
        "Select evolution frame",
        min_value=0,
        max_value=len(times) - 1,
        value=0
    )

    psi = states[frame]

    fig = plot_wavefunction(
        x,
        psi,
        times[frame]
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    st.download_button(
        "Download Wavefunction Plot",
        data=fig_to_bytes(fig),
        file_name="quantum_wavefunction.png",
        mime="image/png"
    )

    plt.close(fig)


with tab2:

    st.subheader("Born Probability Distribution")

    psi = states[frame]

    fig = plot_probability_density(
        x,
        psi,
        potential
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    density = probability_density(psi)

    probability_df = pd.DataFrame({
        "Position": x,
        "Real Wavefunction": np.real(psi),
        "Imaginary Wavefunction": np.imag(psi),
        "Probability Density": density
    })

    st.download_button(
        "Download Probability Data",
        data=probability_df.to_csv(index=False),
        file_name="quantum_probability_data.csv",
        mime="text/csv"
    )

    plt.close(fig)


with tab3:

    st.subheader("Quantum Tunnelling Analysis")

    if simulation_type != "Quantum Tunnelling":

        st.info(
            "Select Quantum Tunnelling in the sidebar "
            "to explore barrier penetration."
        )

    else:

        psi = states[frame]

        fig = plot_tunneling(
            x,
            psi,
            potential
        )

        st.pyplot(
            fig,
            use_container_width=True
        )

        barrier_mask = (
            np.abs(x) <= barrier_width / 2.0
        )

        left_probability = probability_inside_region(
            x,
            psi,
            x_min,
            -barrier_width / 2.0
        )

        barrier_probability = probability_inside_region(
            x,
            psi,
            -barrier_width / 2.0,
            barrier_width / 2.0
        )

        right_probability = probability_inside_region(
            x,
            psi,
            barrier_width / 2.0,
            x_max
        )

        a, b, c = st.columns(3)

        a.metric(
            "Left Region Probability",
            f"{left_probability:.4f}"
        )

        b.metric(
            "Barrier Region Probability",
            f"{barrier_probability:.4f}"
        )

        c.metric(
            "Right Region Probability",
            f"{right_probability:.4f}"
        )

        st.caption(
            "These are instantaneous probabilities in the selected "
            "spatial regions, not asymptotic reflection and transmission "
            "coefficients."
        )

        plt.close(fig)


with tab4:

    st.subheader("Stationary Quantum States")

    if simulation_type in [
        "Harmonic Oscillator",
        "Infinite Potential Well"
    ]:

        number_of_states = st.slider(
            "Number of eigenstates",
            2,
            8,
            5
        )

        energies, eigenfunctions = solve_eigenstates(
            x,
            potential,
            number_of_states
        )

        fig_states = plot_eigenstates(
            x,
            energies,
            eigenfunctions,
            potential
        )

        st.pyplot(
            fig_states,
            use_container_width=True
        )

        fig_spectrum = plot_energy_spectrum(
            energies
        )

        st.pyplot(
            fig_spectrum,
            use_container_width=True
        )

        energy_df = pd.DataFrame({
            "Quantum State": np.arange(number_of_states),
            "Energy": energies
        })

        st.dataframe(
            energy_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Energy Spectrum",
            data=energy_df.to_csv(index=False),
            file_name="quantum_energy_spectrum.csv",
            mime="text/csv"
        )

        plt.close(fig_states)
        plt.close(fig_spectrum)

    else:

        st.info(
            "Select Harmonic Oscillator or Infinite Potential Well "
            "to calculate stationary energy eigenstates."
        )


with tab5:

    st.subheader("Simulation Data")

    frame_data = pd.DataFrame({
        "Position": x,
        "Real Wavefunction": np.real(states[frame]),
        "Imaginary Wavefunction": np.imag(states[frame]),
        "Probability Density": np.abs(states[frame]) ** 2,
        "Potential": potential
    })

    st.dataframe(
        frame_data,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Complete Frame Data",
        data=frame_data.to_csv(index=False),
        file_name="quantum_simulation_data.csv",
        mime="text/csv"
    )

    evolution_norms = np.sum(
        np.abs(states) ** 2,
        axis=1
    ) * (x[1] - x[0])

    norm_df = pd.DataFrame({
        "Time": times,
        "Total Probability": evolution_norms
    })

    st.subheader("Probability Conservation")

    fig_norm, ax_norm = plt.subplots(
        figsize=(9, 4)
    )

    ax_norm.plot(
        times,
        evolution_norms
    )

    ax_norm.set_xlabel("Time")
    ax_norm.set_ylabel("Total Probability")

    ax_norm.set_title(
        "Wavefunction Norm During Time Evolution"
    )

    ax_norm.grid(alpha=0.25)

    st.pyplot(
        fig_norm,
        use_container_width=True
    )

    st.download_button(
        "Download Norm Conservation Data",
        data=norm_df.to_csv(index=False),
        file_name="probability_conservation.csv",
        mime="text/csv"
    )

    plt.close(fig_norm)


st.divider()

st.caption(
    "Durodola Daniel | Computational Physics and Scientific Computing"
)

st.caption(
    "Numerical solutions of the one-dimensional time-dependent "
    "Schrödinger equation using the Crank–Nicolson method."
)

st.caption(
    "Natural units: ℏ = 1, m = 1."
)
