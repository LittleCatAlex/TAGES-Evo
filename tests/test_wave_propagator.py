import numpy as np
import pytest
from tages.seismic.wave_propagator import (
    compute_haskell_transfer_function,
    compute_quarter_wavelength_f0,
    build_voxel_1d_stratified_profile,
    FACIES_ROCK_PHYSICS
)

def test_haskell_transfer_function_single_layer():
    # Single layer of thickness 30m, Vs = 200 m/s over bedrock Vs = 760 m/s
    # Theoretical quarter-wavelength fundamental frequency f0 = Vs / (4H) = 200 / (4 * 30) = 1.67 Hz
    thicks = np.array([30.0])
    vs = np.array([200.0])
    densities = np.array([1.90])
    qs = np.array([25.0])

    res = compute_haskell_transfer_function(
        thicknesses=thicks,
        vs=vs,
        densities=densities,
        qs=qs,
        vs_bedrock=760.0,
        density_bedrock=2.35,
        freq_range=(0.2, 5.0),
        n_freqs=300
    )

    assert "f0" in res
    assert "amplification" in res
    assert abs(res["f0"] - 1.67) < 0.15, f"Expected f0 ~ 1.67 Hz, got {res['f0']}"
    assert res["peak_amp"] > 2.0, "Fundamental resonance should have amplification > 2.0"

def test_quarter_wavelength_formula():
    f0 = compute_quarter_wavelength_f0(vs=200.0, h=50.0)
    assert abs(f0 - 1.0) < 1e-4

def test_build_voxel_1d_stratified_profile():
    depths = np.linspace(0, 300, 31)
    lith_col = np.full(31, 2)  # All clay
    lith_col[20:] = 8         # Mudstone bedrock

    prof = build_voxel_1d_stratified_profile(
        depths=depths,
        lith_col=lith_col,
        z_eng=60.0,
        z_ac=250.0,
        basin_key="chianan"
    )

    assert prof["h_eff_voxel_m"] > 20.0
    assert len(prof["thicks"]) == len(prof["vs_layers"])
    assert prof["vs30_voxel_ms"] > 100.0
    assert len(prof["vs_layers"]) >= 14


def test_haskell_single_layer_analytical_exact():
    """Verify single-layer |H(f)| against exact analytical solution and monotonic mode decay."""
    h, vs, rho, qs = 50.0, 200.0, 1.9, 20.0
    vs_b, rho_b, qs_b = 760.0, 2.35, 65.0

    res = compute_haskell_transfer_function(
        thicknesses=np.array([h]),
        vs=np.array([vs]),
        densities=np.array([rho]),
        qs=np.array([qs]),
        vs_bedrock=vs_b,
        density_bedrock=rho_b,
        qs_bedrock=qs_b,
        freq_range=(0.2, 12.0),
        n_freqs=1200,
    )
    freqs = res["freqs"]
    amp = res["amplification"]

    vs1_s = vs * (1.0 + 1j / (2.0 * qs))
    vsb_s = vs_b * (1.0 + 1j / (2.0 * qs_b))
    z1_zb = (rho * vs1_s) / (rho_b * vsb_s)
    omega = 2.0 * np.pi * freqs
    exact = np.abs(1.0 / (np.cos(omega * h / vs1_s) + 1j * z1_zb * np.sin(omega * h / vs1_s)))
    assert float(np.max(np.abs(amp - exact))) < 1e-10

    # Strict viscoelastic decay across modes 1..5 (no negative-damping blowup)
    mode_amps = [float(amp[int(np.argmin(np.abs(freqs - (2 * m - 1) * vs / (4.0 * h))))]) for m in range(1, 6)]
    for i in range(len(mode_amps) - 1):
        assert mode_amps[i] > mode_amps[i + 1], f"Mode {i+1} ({mode_amps[i]}) <= Mode {i+2} ({mode_amps[i+1]})"

    # 10-sublayer split invariance
    res_sub = compute_haskell_transfer_function(
        thicknesses=np.full(10, h / 10.0),
        vs=np.full(10, vs),
        densities=np.full(10, rho),
        qs=np.full(10, qs),
        vs_bedrock=vs_b,
        density_bedrock=rho_b,
        qs_bedrock=qs_b,
        freq_range=(0.2, 12.0),
        n_freqs=1200,
    )
    assert float(np.max(np.abs(amp - res_sub["amplification"]))) < 1e-10


def test_haskell_3layer_inhomogeneous_vs_bvp():
    """Verify inhomogeneous 3-layer Thomson-Haskell against independent 7x7 BVP solver."""
    h = [15.0, 20.0, 25.0]
    vs = [160.0, 230.0, 340.0]
    rho = [1.85, 1.95, 2.05]
    q = [15.0, 22.0, 30.0]
    vs_b, rho_b, q_b = 760.0, 2.35, 65.0

    res = compute_haskell_transfer_function(
        thicknesses=np.array(h),
        vs=np.array(vs),
        densities=np.array(rho),
        qs=np.array(q),
        vs_bedrock=vs_b,
        density_bedrock=rho_b,
        qs_bedrock=q_b,
        freq_range=(0.5, 5.0),
        n_freqs=10,
    )
    vs_s = [v * (1.0 + 1j / (2.0 * qi)) for v, qi in zip(vs, q)]
    mu_s = [(r * 1000.0) * (v ** 2) for r, v in zip(rho, vs_s)]
    zb = (rho_b * 1000.0) * (vs_b * (1.0 + 1j / (2.0 * q_b)))

    for idx, f in enumerate(res["freqs"]):
        omega = 2.0 * np.pi * f
        k_s = [omega / v for v in vs_s]
        M = np.zeros((7, 7), dtype=complex)
        rhs = np.zeros(7, dtype=complex)
        M[0, 0], M[0, 1] = 1.0, -1.0
        e0m, e0p = np.exp(-1j * k_s[0] * h[0]), np.exp(1j * k_s[0] * h[0])
        M[1, 0], M[1, 1], M[1, 2], M[1, 3] = e0m, e0p, -1.0, -1.0
        M[2, 0], M[2, 1], M[2, 2], M[2, 3] = -1j * mu_s[0] * k_s[0] * e0m, 1j * mu_s[0] * k_s[0] * e0p, 1j * mu_s[1] * k_s[1], -1j * mu_s[1] * k_s[1]
        e1m, e1p = np.exp(-1j * k_s[1] * h[1]), np.exp(1j * k_s[1] * h[1])
        M[3, 2], M[3, 3], M[3, 4], M[3, 5] = e1m, e1p, -1.0, -1.0
        M[4, 2], M[4, 3], M[4, 4], M[4, 5] = -1j * mu_s[1] * k_s[1] * e1m, 1j * mu_s[1] * k_s[1] * e1p, 1j * mu_s[2] * k_s[2], -1j * mu_s[2] * k_s[2]
        e2m, e2p = np.exp(-1j * k_s[2] * h[2]), np.exp(1j * k_s[2] * h[2])
        M[5, 4], M[5, 5], M[5, 6] = e2m, e2p, -1.0
        rhs[5] = 0.5
        M[6, 4], M[6, 5], M[6, 6] = -1j * mu_s[2] * k_s[2] * e2m, 1j * mu_s[2] * k_s[2] * e2p, 1j * omega * zb
        rhs[6] = 0.5 * 1j * omega * zb
        sol = np.linalg.solve(M, rhs)
        bvp_amp = float(np.abs(sol[0] + sol[1]))
        assert abs(res["amplification"][idx] - bvp_amp) < 1e-10
