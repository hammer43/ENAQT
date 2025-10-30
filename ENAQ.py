!pip install numpy matplotlib tqdm

# %% ENAQT Simulation with Sink and Auto Plots
import numpy as np, matplotlib.pyplot as plt
from tqdm import tqdm

# ---------------- PARAMETERS ----------------
N_SITES = 3
COUPLING_J = 1.0
ENERGIES = np.array([0.0, 1.0, 0.0])  # Donor, Bridge, Acceptor
GAMMA_SINK = 0.2
DT = 0.05
T_MAX = 30.0
STEPS = int(T_MAX / DT)
GAMMA_VALUES = np.linspace(0, 2.5, 20)
N_TRAJ = 300  # fewer for speed

# ---------------- HELPERS ----------------
def hamiltonian():
    H = np.zeros((N_SITES, N_SITES), dtype=complex)
    for i in range(N_SITES):
        H[i, i] = ENERGIES[i]
        if i < N_SITES - 1:
            H[i, i+1] = H[i+1, i] = COUPLING_J
    return H

def evolve_trajectory(gamma):
    H = hamiltonian()
    psi = np.zeros(N_SITES + 1, dtype=complex)  # +1 for sink
    psi[0] = 1.0  # donor
    rng = np.random.default_rng()
    for t in range(STEPS):
        # Unitary step
        psi[:-1] -= 1j * DT * (H @ psi[:-1])
        # Dephasing on bridge site
        psi[1] *= np.exp(-gamma * DT)
        # Sink jump
        p_jump = GAMMA_SINK * DT * abs(psi[2])**2
        if rng.random() < p_jump:
            psi[:] = 0
            psi[-1] = 1.0
            return t * DT  # capture time
        else:
            psi[2] *= np.sqrt(1 - GAMMA_SINK * DT)
        psi[:-1] /= np.linalg.norm(psi[:-1]) + 1e-12
    return None  # no capture

# ---------------- MAIN LOOP ----------------
eta_vals, t_mean = [], []
for g in tqdm(GAMMA_VALUES, desc="Scanning dephasing"):
    captures = []
    for _ in range(N_TRAJ):
        ct = evolve_trajectory(g)
        if ct is not None:
            captures.append(ct)
    eta_vals.append(len(captures)/N_TRAJ)
    t_mean.append(np.mean(captures) if captures else np.nan)

# ---------------- PLOTS ----------------
fig, ax = plt.subplots(1, 2, figsize=(11,4))
ax[0].plot(GAMMA_VALUES, eta_vals, 'o-', label='Capture efficiency η')
ax[0].set_xlabel('Dephasing rate γ')
ax[0].set_ylabel('η')
ax[0].set_title('ENAQT Efficiency Curve')
ax[0].legend(); ax[0].grid()

ax[1].plot(GAMMA_VALUES, t_mean, 's--', color='orange', label='⟨T⟩')
ax[1].set_xlabel('Dephasing rate γ')
ax[1].set_ylabel('Mean capture time ⟨T⟩')
ax[1].set_title('ENAQT Capture-Time Minimum')
ax[1].legend(); ax[1].grid()

plt.tight_layout()
plt.show()

print("\nγ, η, ⟨T⟩:")
for g, e, t in zip(GAMMA_VALUES, eta_vals, t_mean):
    print(f"{g:.2f}, {e:.3f}, {t:.2f}")
