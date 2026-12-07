# Quantum Mechanics and Wavefunction Dynamics

A computational framework for exploring quantum states, wavefunctions, probability distributions, tunnelling and energy quantization through numerical solutions of the Schrödinger equation.

Author: Durodola Daniel
Field: Computational Physics and Scientific Computing
Language: Python
Numerical Method: Crank–Nicolson finite-difference scheme

⸻

# Overview

Quantum mechanics describes physical systems through wavefunctions whose evolution is governed by the Schrödinger equation.

This project implements a numerical framework for investigating one-dimensional quantum systems, including time-dependent wavefunction evolution, quantum tunnelling, stationary states and quantized energy spectra.

The application combines numerical linear algebra, finite-difference methods and interactive scientific visualization to explore the relationship between quantum states and their measurable probability distributions.

The project is designed to demonstrate computational approaches to fundamental quantum mechanical problems.

# Features

* Numerical solution of the time-dependent Schrödinger equation.
* Crank–Nicolson finite-difference time evolution.
* Gaussian wavepacket initialization.
* Quantum tunnelling through a square potential barrier.
* Infinite potential well eigenstates.
* Quantum harmonic oscillator energy eigenstates.
* Probability density visualization using the Born rule.
* Numerical energy spectrum calculations.
* Probability conservation monitoring.
* Interactive Streamlit dashboard.
* Exportable numerical data and scientific figures.
* Automated numerical validation tests.

# Interactive Application

The application provides an interactive environment for investigating different quantum systems and their time evolution.

1. Wavefunction Evolution

Visualizes the real and imaginary components of a quantum wavefunction as it evolves in time.

2. Probability Density

Displays the spatial probability distribution associated with the wavefunction.

According to the Born rule:

[
P(x,t)=|\psi(x,t)|^2
]

3. Quantum Tunnelling

Models the interaction of a Gaussian wavepacket with a finite potential barrier and visualizes the resulting probability distribution.

4. Energy Eigenstates

Calculates and visualizes stationary states and their associated energy eigenvalues for selected quantum systems.

5. Quantized Energy Spectrum

Displays the calculated discrete energy levels of the selected quantum system.

6. Probability Conservation

Tracks the integrated probability density throughout numerical time evolution.

⸻

# Mathematical Framework

Time-Dependent Schrödinger Equation

The governing equation is:

[
i\hbar\frac{\partial\psi(x,t)}{\partial t}

-\frac{\hbar^2}{2m}
\frac{\partial^2\psi(x,t)}{\partial x^2}
+
V(x)\psi(x,t)
]

The implementation uses natural units:

[
\hbar=1,\qquad m=1
]

Therefore:

[
i\frac{\partial\psi}{\partial t}

-\frac{1}{2}\frac{\partial^2\psi}{\partial x^2}
+
V(x)\psi
]

Probability Density

The probability density is calculated using:

[
\rho(x,t)=|\psi(x,t)|^2
]

For a normalized wavefunction:

[
\int_{-\infty}^{\infty}|\psi(x,t)|^2dx=1
]

Crank–Nicolson Method

The time evolution is calculated using the Crank–Nicolson discretization:

[
\left(I+\frac{i\Delta t}{2}H\right)\psi^{n+1}

\left(I-\frac{i\Delta t}{2}H\right)\psi^n
]

where (H) is the discretized Hamiltonian.

The method is implicit and norm-preserving for a time-independent Hermitian Hamiltonian under the corresponding discrete inner product.

Stationary States

The time-independent Schrödinger equation is:

[
H\psi_n=E_n\psi_n
]

The numerical eigenvalue problem is solved using a symmetric tridiagonal Hamiltonian matrix.

⸻

# Physical Systems

Free Gaussian Wavepacket

A Gaussian wavepacket is initialized with a specified position, momentum and spatial width.

Its subsequent evolution demonstrates wavepacket propagation and dispersion.

Quantum Tunnelling

A finite square potential barrier is introduced to investigate the penetration of a wavefunction into and beyond a classically forbidden region.

The simulation illustrates the spatial distribution of the quantum probability density during barrier interaction.

Infinite Potential Well

The infinite potential well is represented by a finite computational domain with Dirichlet boundary conditions.

The numerical eigenstates and energies can be compared with the analytical energy spectrum:

[
E_n=\frac{n^2\pi^2\hbar^2}{2mL^2}
]

where (L) is the width of the well.

Quantum Harmonic Oscillator

The harmonic oscillator potential is:

[
V(x)=\frac{1}{2}m\omega^2x^2
]

Its analytical energy spectrum in the selected natural units is:

[
E_n=\left(n+\frac{1}{2}\right)\omega
]

The numerical eigenvalues can be compared with these analytical values to evaluate the accuracy of the discretized Hamiltonian.

⸻

# Numerical Implementation

The project uses:

Component	Implementation
Spatial discretization	Uniform finite-difference grid
Time evolution	Crank–Nicolson method
Hamiltonian	Tridiagonal matrix
Linear system	Banded matrix solver
Eigenvalue calculation	Symmetric tridiagonal eigensolver
Wavefunction normalization	Discrete numerical integration
Visualization	Matplotlib and Plotly
Interactive interface	Streamlit
Validation	Pytest

# Installation

Clone the repository:

git clone https://github.com/DurodolaDaniel/quantum-mechanics-wavefunction-dynamics.git

Enter the project directory:

cd quantum-mechanics-wavefunction-dynamics

Create a virtual environment:

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

Activate it on Linux or macOS:

source venv/bin/activate

Install dependencies:

pip install -r requirements.txt

# Running the Application

Launch the interactive dashboard:

streamlit run app.py

The application allows users to select a quantum system, configure simulation parameters, run numerical evolution and examine the resulting wavefunctions and probability distributions.

# Running the Tests

Execute the numerical validation suite:

pytest -v

The tests examine:

* Spatial grid construction.
* Wavefunction normalization.
* Probability density calculations.
* Potential energy functions.
* Probability conservation during time evolution.
* Eigenstate normalization.
* Eigenstate orthogonality.
* Infinite well ground-state energy.
* Time-evolution output dimensions.
* Boundary conditions.

# Scientific Assumptions and Limitations

This implementation focuses on one-dimensional, non-relativistic quantum systems.

The simulations use natural units with (\hbar=1) and (m=1).

The spatial domain is finite and uses Dirichlet boundary conditions at its endpoints. Consequently, wavefunction reflections from the computational boundaries can occur if the wavepacket reaches them.

The potential is assumed to be time-independent during each simulation.

The tunnelling visualization displays instantaneous probability distributions. It does not independently calculate asymptotic reflection and transmission coefficients.

The harmonic oscillator and infinite potential well are evaluated numerically using a finite-difference Hamiltonian. Their analytical solutions provide independent reference values for validation.

The implementation does not model spin, relativistic effects, multiple interacting particles or three-dimensional quantum systems.

# Future Development

Potential extensions include:

* Two-dimensional quantum wavepacket propagation.
* Double-well potential systems.
* Time-dependent external potentials.
* Scattering and transmission coefficient calculations.
* Absorbing boundary conditions.
* Higher-order numerical integration methods.
* Quantum wavepacket interference.
* Comparative numerical accuracy and convergence studies.
* Visualization of quantum probability currents.

# Author

Durodola Daniel

Physics Undergraduate | Computational Physics | Scientific Computing

GitHub: DurodolaDaniel

⸻

# License

This project is distributed under the MIT License. 
