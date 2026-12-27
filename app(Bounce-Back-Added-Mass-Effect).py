import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap

try:
    import gradio as gr
    HAS_GRADIO = True
except ImportError:
    HAS_GRADIO = False

# ============================================================
# D2Q9 Lattice Constants
# ============================================================
C = np.array([
    [0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
    [1, 1], [-1, 1], [-1, -1], [1, -1]
], dtype=int)

OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=int)

W = np.array([
    4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0
], dtype=float)

CFD_CMAP = LinearSegmentedColormap.from_list("cfd_multicolor", [
    (0.00, "#004d99"), (0.10, "#00b7ff"), (0.25, "#00ffd0"), (0.40, "#00ff66"),
    (0.60, "#dfff00"), (0.85, "#ff9a00"), (1.00, "#ff2200")
], N=512)
CFD_CMAP.set_bad(color="white")


def equilibrium(rho, u):
    """D2Q9 BGK equilibrium distribution over the full grid."""
    N = rho.shape[0]
    feq = np.empty((9, N, N), dtype=float)
    ux, uy = u[0], u[1]
    usqr = ux * ux + uy * uy
    for i in range(9):
        cu = 3.0 * (C[i, 0] * ux + C[i, 1] * uy)
        feq[i] = rho * W[i] * (1.0 + cu + 0.5 * cu * cu - 1.5 * usqr)
    return feq


def equilibrium_local(rho_val, u_x, u_y):
    """D2Q9 BGK equilibrium for a 1D slice of nodes (refilling / inflow)."""
    feq = np.empty((9, len(rho_val)), dtype=float)
    usqr = u_x * u_x + u_y * u_y
    for i in range(9):
        cu = 3.0 * (C[i, 0] * u_x + C[i, 1] * u_y)
        feq[i] = rho_val * W[i] * (1.0 + cu + 0.5 * cu * cu - 1.5 * usqr)
    return feq


def smooth_medusa_stroke(phase, asymmetry_val):
    """
    Strictly single-peak asymmetric periodic stroke (no double peaks at any asymmetry 0..10).
    Slow upstroke (dy/dphase > 0) and fast downstroke (dy/dphase < 0).
    Peak speed ratio = (1 - duty_dn) / duty_dn, ranging from 1.0x (asym=0) to 4.0x (asym=10).
    """
    a = np.clip(asymmetry_val / 10.0, 0.0, 1.0)
    duty_dn = 0.5 - 0.3 * a                  # 0.50 (sym) -> 0.20 (4x faster downstroke)
    pi_u = 2.0 * np.pi * (1.0 - duty_dn)     # duration of slow upstroke in phase
    pi_d = 2.0 * np.pi * duty_dn             # duration of fast downstroke in phase

    phi = float(phase) % (2.0 * np.pi)
    if phi < pi_u:
        arg = np.pi * phi / pi_u
        y_val = -np.cos(arg)
        dy_dphase = (np.pi / pi_u) * np.sin(arg)
    else:
        arg = np.pi * (phi - pi_u) / pi_d
        y_val = np.cos(arg)
        dy_dphase = -(np.pi / pi_d) * np.sin(arg)

    return y_val, dy_dphase, (1.0 - duty_dn) / duty_dn


def compute_si_scaling(
    N, chord_m, span_m, rho_phys, nu_phys,
    freq_hz, amp_m, asymmetry, slide_angle_deg, inflow_mps,
    max_lat_ma=0.20, tau_target=0.58
):
    """
    Computes physically consistent SI <-> Lattice Boltzmann unit conversion.
    Guarantees low lattice Mach number (compressibility control) and stable tau.
    """
    semi_major_lat = max(18.0, float(N) * 0.125)  # chord = 2 * semi_major = 0.25 * N
    semi_minor_lat = semi_major_lat * 0.24        # same aspect ratio as original (12 / 50)
    chord_lat = 2.0 * semi_major_lat

    dx = chord_m / chord_lat                      # m / lattice unit

    # Estimate peak physical deformation velocity
    beta_deg = np.clip(abs(slide_angle_deg), 0.0, 90.0)
    w_wave = beta_deg / 90.0
    w_perp = 1.0 - w_wave
    a_norm = np.clip(asymmetry / 10.0, 0.0, 1.0)
    duty_dn = 0.5 - 0.3 * a_norm
    peak_factor_medusa = 0.5 / duty_dn            # 1.0 (sym) -> 2.5 (asym=10)
    omega_phys = 2.0 * np.pi * freq_hz

    v_peak_perp = amp_m * 1.8 * omega_phys * peak_factor_medusa * w_perp
    v_peak_wave = amp_m * 1.5 * omega_phys * (1.0 + a_norm * 0.96) * w_wave
    v_char_phys = max(v_peak_perp + v_peak_wave, abs(inflow_mps), 1e-4)

    # Time step from target lattice Mach number (Ma = |u_lat| * sqrt(3) <= max_lat_ma)
    u_lat_max_allowed = max_lat_ma / np.sqrt(3.0)
    dt_mach = u_lat_max_allowed * dx / v_char_phys

    # Time step from chosen relaxation time tau: nu_lat = (tau - 0.5)/3 = nu_phys * dt / dx^2
    nu_lat_target = (tau_target - 0.5) / 3.0
    dt_visc = nu_lat_target * (dx * dx) / max(nu_phys, 1e-12)

    dt = min(dt_mach, max(dt_visc, 1e-9))
    nu_lat = nu_phys * dt / (dx * dx)
    tau = 0.5 + 3.0 * nu_lat

    nu_eff_phys = nu_phys
    if tau < 0.515:
        tau = 0.515
        nu_lat = (tau - 0.5) / 3.0
        dt = dt_mach
        nu_eff_phys = nu_lat * (dx * dx) / dt
    elif tau > 1.2:
        tau = 1.2
        nu_lat = (tau - 0.5) / 3.0
        dt = nu_lat * (dx * dx) / max(nu_phys, 1e-12)

    force_scale = rho_phys * (dx ** 3) / (dt ** 2) * span_m    # N per lattice force unit
    power_scale = rho_phys * (dx ** 4) / (dt ** 3) * span_m    # W per lattice power unit
    torque_scale = rho_phys * (dx ** 4) / (dt ** 2) * span_m   # N*m per lattice torque unit
    mass_scale = rho_phys * (dx ** 2) * span_m                 # kg per lattice mass unit

    Re_osc = v_char_phys * chord_m / max(nu_eff_phys, 1e-12)

    return {
        "dx": dx,
        "dt": dt,
        "tau": tau,
        "nu_lat": nu_lat,
        "nu_eff_phys": nu_eff_phys,
        "semi_major_lat": semi_major_lat,
        "semi_minor_lat": semi_minor_lat,
        "chord_lat": chord_lat,
        "v_char_phys": v_char_phys,
        "force_scale": force_scale,
        "power_scale": power_scale,
        "torque_scale": torque_scale,
        "mass_scale": mass_scale,
        "Re_osc": Re_osc,
    }


def get_body_geometry(
    X, Y, cx, cy, attack_angle_rad, slide_angle_deg, phase,
    amplitude_lat, wavelength, asymmetry_val,
    semi_major, semi_minor, d_phase_dt
):
    """
    Body mask and analytical deformation velocity (in lattice units/step).
    Uses smooth single-peak medusa stroke (no double peaks at high asymmetry).
    """
    cos_a = np.cos(attack_angle_rad)
    sin_a = np.sin(attack_angle_rad)

    Xc = X - cx
    Yc = Y - cy

    Xr = Xc * cos_a + Yc * sin_a
    Yr = -Xc * sin_a + Yc * cos_a

    beta_deg = np.clip(abs(slide_angle_deg), 0.0, 90.0)
    w_wave = beta_deg / 90.0
    w_perp = 1.0 - w_wave

    asym_factor = np.clip(asymmetry_val / 10.0, 0.0, 0.8) if asymmetry_val > 1e-4 else 0.0

    # Smooth single-peak perpendicular asymmetric flapping ("medusa" mode)
    center_bow = np.maximum(0.0, 1.0 - (Xr / semi_major) ** 2)
    y_stroke, dy_dphase, _ = smooth_medusa_stroke(phase, asymmetry_val)
    bow_offset = amplitude_lat * 1.8 * y_stroke * center_bow * w_perp
    d_bow_dt = amplitude_lat * 1.8 * (dy_dphase * d_phase_dt) * center_bow * w_perp

    # Traveling wave mode
    ship_length = semi_major * 2.0
    k = (2.0 * np.pi) / (ship_length * max(0.1, wavelength))
    wave_phase_shift = Xr * k - phase
    tail_amp = 1.0 + (asym_factor * 1.2) * (Xr / semi_major)
    wave_offset = amplitude_lat * 1.5 * tail_amp * np.sin(wave_phase_shift) * w_wave
    d_wave_dt = -amplitude_lat * 1.5 * tail_amp * d_phase_dt * np.cos(wave_phase_shift) * w_wave

    Yr_bent = Yr - (bow_offset + wave_offset)
    body_mask = (Xr ** 2) / (semi_major ** 2) + (Yr_bent ** 2) / (semi_minor ** 2) < 1.0

    v_deform_local = d_bow_dt + d_wave_dt
    normal_x = -sin_a
    normal_y = cos_a

    return body_mask, v_deform_local * normal_x, v_deform_local * normal_y


def run_lbm_si(
    steps=600,
    N=200,
    mode="Tethered (Force & Thrust)",
    chord_m=0.15,
    span_m=0.10,
    rho_phys=998.0,
    nu_phys=1.004e-6,
    mass_kg=0.25,
    gravity_mps2=0.0,
    buoyancy_accel_mps2=0.0,
    inflow_mps=0.0,
    attack_angle_deg=0.0,
    slide_angle_deg=0.0,
    yaw_torque_nm=0.0,
    frequency_hz=3.0,
    amplitude_m=0.005,
    asymmetry=2.0,
    wavelength=0.85,
    tau_target=0.58,
    max_lat_ma=0.20,
    use_correct_momentum=True,
    vis_mode="Pressure (Pa)",
    make_video=True,
    frame_stride=4,
):
    """
    Runs the corrected D2Q9 LBM simulation in SI units with strict momentum balance,
    mask-artifact compensation, added-mass stabilization, smooth single-peak asymmetry,
    and displacement/velocity plots.
    """
    N = int(N)
    steps = int(steps)
    sc = compute_si_scaling(
        N=N, chord_m=chord_m, span_m=span_m,
        rho_phys=rho_phys, nu_phys=nu_phys,
        freq_hz=frequency_hz, amp_m=amplitude_m,
        asymmetry=asymmetry, slide_angle_deg=slide_angle_deg,
        inflow_mps=inflow_mps, max_lat_ma=max_lat_ma, tau_target=tau_target,
    )

    _, _, speed_ratio = smooth_medusa_stroke(0.0, asymmetry)

    dx = sc["dx"]
    dt = sc["dt"]
    tau = sc["tau"]
    omega = 1.0 / tau
    semi_major = sc["semi_major_lat"]
    semi_minor = sc["semi_minor_lat"]
    amp_lat = amplitude_m / dx
    u_inf_lat = inflow_mps * dt / dx

    X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")

    # Initial fluid state (at rest or uniform inflow u_inf_lat along +x)
    rho = np.ones((N, N), dtype=float)
    u = np.zeros((2, N, N), dtype=float)
    u[0, :, :] = u_inf_lat
    f = equilibrium(rho, u)

    cx0 = float(N) * 0.5
    cy0 = float(N) * 0.5
    cx, cy = cx0, cy0

    # Rigid body state in lattice units
    v_x = 0.0
    v_y = 0.0
    ang_vel_rad = 0.0  # radians per step
    attack_rad = np.deg2rad(attack_angle_deg)

    # Mass & 2D added mass in lattice units (prevents explicit Euler NaN blow-up)
    mass_lat = max(mass_kg / sc["mass_scale"], 1e-3)
    displaced_mass_lat = np.pi * semi_major * semi_minor
    added_mass_perp_lat = np.pi * semi_major * semi_major
    moment_of_inertia_lat = 0.25 * (mass_lat + 0.5 * added_mass_perp_lat) * (
        semi_major ** 2 + semi_minor ** 2
    )
    m_eff_lat = mass_lat + 0.5 * added_mass_perp_lat

    displaced_mass_kg = displaced_mass_lat * sc["mass_scale"]
    added_mass_kg = added_mass_perp_lat * sc["mass_scale"]

    # Sponge layer near boundaries (absorbs acoustic waves)
    sponge_mask = np.zeros((N, N), dtype=float)
    margin = max(12, int(0.08 * N))
    for idx in range(margin):
        factor = ((margin - idx) / margin) ** 2 * 0.15
        sponge_mask[idx, :] = np.maximum(sponge_mask[idx, :], factor)
        sponge_mask[-1 - idx, :] = np.maximum(sponge_mask[-1 - idx, :], factor)
        sponge_mask[:, idx] = np.maximum(sponge_mask[:, idx], factor)
        sponge_mask[:, -1 - idx] = np.maximum(sponge_mask[:, -1 - idx], factor)

    # Initial body mask at phase=0
    phase = 0.0
    d_phase = 2.0 * np.pi * frequency_hz * dt
    prev_body_mask, _, _ = get_body_geometry(
        X, Y, cx, cy, attack_rad, slide_angle_deg, phase,
        amp_lat, wavelength, asymmetry, semi_major, semi_minor, d_phase
    )

    fluid_mask_prev = ~prev_body_mask
    fluid_px_prev = float(np.sum(np.sum(f * C[:, 0].reshape(9, 1, 1), axis=0)[fluid_mask_prev]))
    fluid_py_prev = float(np.sum(np.sum(f * C[:, 1].reshape(9, 1, 1), axis=0)[fluid_mask_prev]))

    # History buffers (in SI units)
    t_hist = []
    fx_raw_hist, fy_raw_hist = [], []
    fx_corr_hist, fy_corr_hist = [], []
    art_fx_hist, art_fy_hist = [], []
    res_x_hist, res_y_hist = [], []
    pin_hist, pout_hist = [], []
    disp_x_mm_hist, disp_y_mm_hist = [], []
    vx_mms_hist, vy_mms_hist = [], []
    max_ma_seen = 0.0

    # Video setup
    imgs = []
    fig_vid = None
    ax_vid = None
    if make_video:
        fig_vid, ax_vid = plt.subplots(figsize=(6.5, 6.5), facecolor="#121212")
        ax_vid.set_facecolor("#121212")
        ax_vid.axis("off")
        fig_vid.tight_layout(pad=0.2)

    is_tethered = mode.startswith("Tethered")
    rho_0 = 1.0

    buoy_fy_lat = -(gravity_mps2 - buoyancy_accel_mps2) * (dt ** 2 / dx) * mass_lat
    ctrl_torque_lat = yaw_torque_nm / sc["torque_scale"]

    for step in range(steps):
        phase += d_phase

        # 1. Geometry & deformation velocity
        body_mask, v_osc_x, v_osc_y = get_body_geometry(
            X, Y, cx, cy, attack_rad, slide_angle_deg, phase,
            amp_lat, wavelength, asymmetry, semi_major, semi_minor, d_phase
        )

        # 2. Collision (BGK) + Sponge layer
        rho_sum = np.sum(f, axis=0)
        rho_safe = np.maximum(rho_sum, 1e-6)
        ux = np.sum(f * C[:, 0].reshape(9, 1, 1), axis=0) / rho_safe
        uy = np.sum(f * C[:, 1].reshape(9, 1, 1), axis=0) / rho_safe

        fluid_now = ~body_mask
        if np.any(fluid_now):
            u_max_step = float(np.max(np.sqrt(ux[fluid_now] ** 2 + uy[fluid_now] ** 2)))
            ma_step = u_max_step * np.sqrt(3.0)
            if ma_step > max_ma_seen:
                max_ma_seen = ma_step

        u[0], u[1] = ux, uy
        feq = equilibrium(rho_sum, u)
        f_col = f * (1.0 - omega) + omega * feq

        u_sp = np.zeros((2, N, N), dtype=float)
        u_sp[0, :, :] = u_inf_lat
        feq_sp = equilibrium(np.ones((N, N), dtype=float), u_sp)

        sp_mx_before = np.sum(f_col * C[:, 0].reshape(9, 1, 1), axis=0)
        sp_my_before = np.sum(f_col * C[:, 1].reshape(9, 1, 1), axis=0)

        for i in range(9):
            f[i] = f_col[i] * (1.0 - sponge_mask) + feq_sp[i] * sponge_mask

        sp_mx_after = np.sum(f * C[:, 0].reshape(9, 1, 1), axis=0)
        sp_my_after = np.sum(f * C[:, 1].reshape(9, 1, 1), axis=0)

        sponge_dp_x = float(np.sum((sp_mx_after - sp_mx_before)[~prev_body_mask]))
        sponge_dp_y = float(np.sum((sp_my_after - sp_my_before)[~prev_body_mask]))

        # 3. Streaming
        f_streamed = np.empty_like(f)
        for i in range(9):
            f_streamed[i] = np.roll(f[i], (C[i, 0], C[i, 1]), axis=(0, 1))

        # 4. Exact Node Covering & Refilling Bookkeeping (post-streaming)
        covered_nodes = (~prev_body_mask) & body_mask
        fresh_fluid = prev_body_mask & (~body_mask)

        cover_px = 0.0
        cover_py = 0.0
        if np.any(covered_nodes):
            cover_px = float(np.sum(np.sum(f_streamed[:, covered_nodes] * C[:, 0].reshape(9, 1), axis=0)))
            cover_py = float(np.sum(np.sum(f_streamed[:, covered_nodes] * C[:, 1].reshape(9, 1), axis=0)))

        refill_px = 0.0
        refill_py = 0.0
        if np.any(fresh_fluid):
            n_fresh = int(np.sum(fresh_fluid))
            rho_ref = np.full(n_fresh, rho_0, dtype=float)
            ux_ref = np.full(n_fresh, v_x, dtype=float)
            uy_ref = np.full(n_fresh, v_y, dtype=float)
            f_streamed[:, fresh_fluid] = equilibrium_local(rho_ref, ux_ref, uy_ref)
            refill_px = float(np.sum(rho_ref * ux_ref))
            refill_py = float(np.sum(rho_ref * uy_ref))

        # 5. Moving Bounce-Back (Ladd method using constant incompressible rho_0)
        rx = X - cx
        ry = Y - cy
        u_wall_x = v_x - ang_vel_rad * ry + v_osc_x
        u_wall_y = v_y + ang_vel_rad * rx + v_osc_y

        hydro_fx = 0.0
        hydro_fy = 0.0
        hydro_torque = 0.0
        P_in_act = 0.0

        f_post = f_streamed.copy()

        for i in range(1, 9):
            i_opp = OPP[i]
            cx_i, cy_i = C[i, 0], C[i, 1]
            boundary_mask = (~body_mask) & np.roll(body_mask, (-cx_i, -cy_i), axis=(0, 1))

            if np.any(boundary_mask):
                uw_x = u_wall_x[boundary_mask]
                uw_y = u_wall_y[boundary_mask]
                momentum_transfer = 6.0 * W[i] * rho_0 * (cx_i * uw_x + cy_i * uw_y)

                f_incoming = f_streamed[i, boundary_mask]
                f_reflected = f_incoming - momentum_transfer
                f_post[i_opp, boundary_mask] = f_reflected

                dp_x = cx_i * (f_incoming + f_reflected)
                dp_y = cy_i * (f_incoming + f_reflected)

                hydro_fx += float(np.sum(dp_x))
                hydro_fy += float(np.sum(dp_y))

                rx_b = rx[boundary_mask]
                ry_b = ry[boundary_mask]
                hydro_torque += float(np.sum(rx_b * dp_y - ry_b * dp_x))

                P_in_act += float(np.sum(-dp_x * v_osc_x[boundary_mask] - dp_y * v_osc_y[boundary_mask]))

        f = f_post

        # 6. Global fluid momentum residual check
        fluid_mx = np.sum(f * C[:, 0].reshape(9, 1, 1), axis=0)
        fluid_my = np.sum(f * C[:, 1].reshape(9, 1, 1), axis=0)
        fluid_px = float(np.sum(fluid_mx[~body_mask]))
        fluid_py = float(np.sum(fluid_my[~body_mask]))

        d_fluid_px = fluid_px - fluid_px_prev
        d_fluid_py = fluid_py - fluid_py_prev

        exp_dp_x = -hydro_fx + refill_px - cover_px + sponge_dp_x
        exp_dp_y = -hydro_fy + refill_py - cover_py + sponge_dp_y
        res_x = d_fluid_px - exp_dp_x
        res_y = d_fluid_py - exp_dp_y

        fluid_px_prev = fluid_px
        fluid_py_prev = fluid_py
        prev_body_mask = body_mask.copy()

        # Corrected hydrodynamic force (removes mask refill/cover artifact)
        art_fx = -(refill_px - cover_px)
        art_fy = -(refill_py - cover_py)
        corr_fx = hydro_fx + art_fx
        corr_fy = hydro_fy + art_fy

        fx_used = corr_fx if use_correct_momentum else hydro_fx
        fy_used = corr_fy if use_correct_momentum else hydro_fy

        if is_tethered:
            P_out = (-fx_used) * u_inf_lat
        else:
            P_out = fx_used * v_x + fy_used * v_y

        # 7. Rigid-body update (stabilized by added mass)
        if not is_tethered:
            total_fx = fx_used
            total_fy = fy_used + buoy_fy_lat

            v_x += total_fx / m_eff_lat
            v_y += total_fy / m_eff_lat

            cx += v_x
            cy += v_y

            pad = semi_major + margin + 5
            if cx < pad or cx > N - pad:
                v_x = 0.0
                cx = float(np.clip(cx, pad, N - pad))
            if cy < pad or cy > N - pad:
                v_y = 0.0
                cy = float(np.clip(cy, pad, N - pad))

            total_torque = hydro_torque + ctrl_torque_lat
            ang_vel_rad += total_torque / max(moment_of_inertia_lat, 1.0)
            ang_vel_rad *= 0.98
            attack_rad += ang_vel_rad

            lim_rad = np.deg2rad(60.0)
            if attack_rad <= -lim_rad:
                attack_rad = -lim_rad
                ang_vel_rad = 0.0
            elif attack_rad >= lim_rad:
                attack_rad = lim_rad
                ang_vel_rad = 0.0

        # Record SI telemetry
        t_hist.append((step + 1) * dt)
        fx_raw_hist.append(hydro_fx * sc["force_scale"])
        fy_raw_hist.append(hydro_fy * sc["force_scale"])
        fx_corr_hist.append(corr_fx * sc["force_scale"])
        fy_corr_hist.append(corr_fy * sc["force_scale"])
        art_fx_hist.append(art_fx * sc["force_scale"])
        art_fy_hist.append(art_fy * sc["force_scale"])
        res_x_hist.append(res_x * sc["force_scale"])
        res_y_hist.append(res_y * sc["force_scale"])
        pin_hist.append(P_in_act * sc["power_scale"])
        pout_hist.append(P_out * sc["power_scale"])
        disp_x_mm_hist.append((cx - cx0) * dx * 1000.0)
        disp_y_mm_hist.append((cy - cy0) * dx * 1000.0)
        vx_mms_hist.append(v_x * (dx / dt) * 1000.0)
        vy_mms_hist.append(v_y * (dx / dt) * 1000.0)

        # 8. Visualization frame
        if make_video and (step % max(1, int(frame_stride)) == 0):
            p_pa = ((rho_sum - 1.0) / 3.0) * rho_phys * ((dx / dt) ** 2)
            if vis_mode == "Pressure (Pa)":
                data = np.nan_to_num(p_pa, nan=0.0)
                vabs = float(np.percentile(np.abs(data), 99.5)) or 1e-6
                vmin, vmax = -vabs, vabs
            elif vis_mode == "Pressure |ΔP| (Pa)":
                data = np.abs(np.nan_to_num(p_pa, nan=0.0))
                vmax = float(np.percentile(data, 99.7)) or 1e-6
                vmin = 0.0
            else:
                vort_s = ((np.roll(u[1], -1, axis=0) - np.roll(u[1], 1, axis=0)) * 0.5 -
                          (np.roll(u[0], -1, axis=1) - np.roll(u[0], 1, axis=1)) * 0.5) / dt
                data = np.abs(np.nan_to_num(vort_s, nan=0.0))
                vmax = float(np.percentile(data, 99.7)) or 1e-6
                vmin = 0.0

            data[body_mask] = np.nan
            im = ax_vid.imshow(
                data.T, cmap=CFD_CMAP, animated=True,
                origin="lower", vmin=vmin, vmax=vmax, interpolation="bilinear"
            )
            imgs.append([im])

    # Save video
    video_path = None
    if make_video and imgs:
        ani = animation.ArtistAnimation(fig_vid, imgs, interval=40, blit=False)
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        ani.save(tmp.name, fps=25, extra_args=["-vcodec", "libx264"])
        plt.close(fig_vid)
        video_path = tmp.name

    # Compute cycle-averaged SI metrics (exclude first 25% warm-up)
    skip = min(steps // 4, max(0, steps - 1))
    t_arr = np.array(t_hist)
    fx_raw_arr = np.array(fx_raw_hist)
    fy_raw_arr = np.array(fy_raw_hist)
    fx_corr_arr = np.array(fx_corr_hist)
    fy_corr_arr = np.array(fy_corr_hist)
    art_fx_arr = np.array(art_fx_hist)
    art_fy_arr = np.array(art_fy_hist)
    res_x_arr = np.array(res_x_hist)
    res_y_arr = np.array(res_y_hist)
    pin_arr = np.array(pin_hist)
    pout_arr = np.array(pout_hist)
    disp_x_arr = np.array(disp_x_mm_hist)
    disp_y_arr = np.array(disp_y_mm_hist)
    vx_arr = np.array(vx_mms_hist)
    vy_arr = np.array(vy_mms_hist)

    mean_fx_raw = float(np.mean(fx_raw_arr[skip:]))
    mean_fy_raw = float(np.mean(fy_raw_arr[skip:]))
    mean_fx_corr = float(np.mean(fx_corr_arr[skip:]))
    mean_fy_corr = float(np.mean(fy_corr_arr[skip:]))
    mean_art_fx = float(np.mean(art_fx_arr[skip:]))
    mean_art_fy = float(np.mean(art_fy_arr[skip:]))
    mean_pin = float(np.mean(pin_arr[skip:]))
    mean_pin_pos = float(np.mean(np.maximum(pin_arr[skip:], 0.0)))
    mean_pout = float(np.mean(pout_arr[skip:]))
    mean_res_x = float(np.mean(np.abs(res_x_arr[skip:])))
    mean_res_y = float(np.mean(np.abs(res_y_arr[skip:])))
    mean_vx_mms = float(np.mean(vx_arr[skip:]))
    mean_vy_mms = float(np.mean(vy_arr[skip:]))

    eta_pct = (mean_pout / mean_pin_pos * 100.0) if mean_pin_pos > 1e-12 else 0.0
    thrust_mag = float(np.hypot(mean_fx_corr, mean_fy_corr))
    t2p_n_per_w = (thrust_mag / mean_pin_pos) if mean_pin_pos > 1e-12 else 0.0
    strouhal = (frequency_hz * 2.0 * amplitude_m / max(abs(inflow_mps), 1e-6)) if abs(inflow_mps) > 1e-6 else 0.0

    # Diagnostic 4-panel plot in SI units (Force, Power, Displacement, Velocity)
    fig_diag, axes = plt.subplots(4, 1, figsize=(8.2, 8.0), facecolor="#181818", sharex=True)
    for ax in axes:
        ax.set_facecolor("#1e1e1e")
        ax.tick_params(colors="#d0d0d0", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#444444")
        ax.grid(True, color="#2e2e2e", linewidth=0.6)

    axes[0].plot(t_arr, fy_raw_arr, color="#ff9a00", alpha=0.55, label="Fy MEM raw (Н)")
    axes[0].plot(t_arr, fy_corr_arr, color="#00ffd0", linewidth=1.4, label="Fy скорр. (Н)")
    axes[0].plot(t_arr, fx_corr_arr, color="#00b7ff", linewidth=1.1, linestyle="--", label="Fx скорр. (Н)")
    axes[0].set_ylabel("Сила (Н)", color="#d0d0d0", fontsize=9)
    axes[0].legend(loc="upper right", facecolor="#181818", edgecolor="#444444", labelcolor="#d0d0d0", fontsize=7.5, ncol=3)

    axes[1].plot(t_arr, pin_arr, color="#ff5555", linewidth=1.2, label="P_in актуатор (Вт)")
    axes[1].plot(t_arr, pout_arr, color="#00ff66", linewidth=1.2, label="P_out полезная (Вт)")
    axes[1].set_ylabel("Мощность (Вт)", color="#d0d0d0", fontsize=9)
    axes[1].legend(loc="upper right", facecolor="#181818", edgecolor="#444444", labelcolor="#d0d0d0", fontsize=7.5, ncol=2)

    axes[2].plot(t_arr, disp_y_arr, color="#00ffd0", linewidth=1.4, label="Δy (мм)")
    axes[2].plot(t_arr, disp_x_arr, color="#00b7ff", linewidth=1.1, linestyle="--", label="Δx (мм)")
    axes[2].set_ylabel("Смещение (мм)", color="#d0d0d0", fontsize=9)
    axes[2].legend(loc="upper right", facecolor="#181818", edgecolor="#444444", labelcolor="#d0d0d0", fontsize=7.5, ncol=2)

    axes[3].plot(t_arr, vy_arr, color="#ffaa00", linewidth=1.3, label="vy (мм/с)")
    axes[3].plot(t_arr, vx_arr, color="#66aaff", linewidth=1.1, linestyle="--", label="vx (мм/с)")
    axes[3].set_xlabel("Время (с)", color="#d0d0d0", fontsize=9)
    axes[3].set_ylabel("Скорость (мм/с)", color="#d0d0d0", fontsize=9)
    axes[3].legend(loc="upper right", facecolor="#181818", edgecolor="#444444", labelcolor="#d0d0d0", fontsize=7.5, ncol=2)

    fig_diag.tight_layout(h_pad=0.6)

    st_text = f", St = {strouhal:.2f}" if strouhal > 0 else ""
    summary_md = (
        f"### Результаты в системе СИ (SI)\n"
        f"- **Сетка и масштабирование:** N = {N}, Δx = {dx*1000:.3f} мм, Δt = {dt*1000:.4f} мс, "
        f"время расчёта = {t_arr[-1]:.3f} с ({steps} шагов)\n"
        f"- **Вязкость и числа подобия:** τ = {tau:.3f}, ν_eff = {sc['nu_eff_phys']:.3e} м²/с "
        f"(цель {nu_phys:.3e}), Re_osc = {sc['Re_osc']:.1f}, Ma_max = {max_ma_seen:.3f}{st_text}\n"
        f"- **Асимметрия полутактов (медуза, гладкий 1 пик):** отношение пиков вниз/вверх = {speed_ratio:.2f}×\n"
        f"- **Массы:** тело = {mass_kg:.3f} кг | вытесненная жидкость = {displaced_mass_kg:.3f} кг | "
        f"2D присоединённая масса = {added_mass_kg:.3f} кг\n"
        f"- **Средняя сила (raw MEM):** Fx = {mean_fx_raw:+.5f} Н, Fy = {mean_fy_raw:+.5f} Н\n"
        f"- **Артефакт маски (refill − cover):** Fx = {mean_art_fx:+.5f} Н, Fy = {mean_art_fy:+.5f} Н\n"
        f"- **Скорректированная тяга:** Fx = {mean_fx_corr:+.5f} Н, Fy = {mean_fy_corr:+.5f} Н\n"
        f"- **Движение центра масс:** итог Δx = {disp_x_arr[-1]:+.2f} мм, Δy = {disp_y_arr[-1]:+.2f} мм | "
        f"сред. скорость vx = {mean_vx_mms:+.2f} мм/с, vy = {mean_vy_mms:+.2f} мм/с\n"
        f"- **Мощность и КПД:** P_in = {mean_pin:.5f} Вт (P+ = {mean_pin_pos:.5f} Вт), "
        f"P_out = {mean_pout:.5f} Вт, η = {eta_pct:+.2f}%, |F|/P+ = {t2p_n_per_w:.3f} Н/Вт\n"
        f"- **Средняя невязка импульса:** |rx| = {mean_res_x:.3e} Н, |ry| = {mean_res_y:.3e} Н"
    )

    return video_path, fig_diag, summary_md


# ============================================================
# Gradio Interface (SI units, no LaTeX)
# ============================================================
def build_demo():
    with gr.Blocks(title="Vibrowing LBM CFD — SI Units") as demo:
        with gr.Column(elem_classes="border-class"):
            gr.Markdown("## Симуляция виброкрыла LBM (D2Q9) — система СИ с графиками смещения и скорости")
            with gr.Row():
                video_out = gr.Video(label="Поле потока (1:1)", elem_classes="square-video-box")
                diag_out = gr.Plot(label="Сила (Н), мощность (Вт), смещение (мм) и скорость (мм/с)")
            summary_out = gr.Markdown("Нажмите **ЗАПУСТИТЬ РАСЧЁТ (СИ)** для получения баланса импульса, тяги, смещения и КПД.")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Сетка и режим")
                    mode = gr.Radio(
                        ["Tethered (Force & Thrust)", "Free-Swimming"],
                        value="Free-Swimming", label="Режим"
                    )
                    steps = gr.Slider(200, 4000, value=2400, step=200, label="Шагов расчёта (время увеличено вдвое)")
                    grid_n = gr.Slider(120, 400, value=200, step=20, label="Разрешение сетки N")
                    use_corr = gr.Checkbox(value=True, label="Компенсировать артефакт маски (refill − cover)")
                    vis_mode = gr.Radio(
                        ["Pressure (Pa)", "Pressure |ΔP| (Pa)", "Vorticity (1/s)"],
                        value="Pressure (Pa)", label="Поле визуализации"
                    )
                with gr.Column():
                    gr.Markdown("#### Геометрия и кинематика (СИ)")
                    chord_m = gr.Number(value=0.15, label="Хорда крыла L (м)")
                    span_m = gr.Number(value=0.10, label="Размах / глубина S (м)")
                    freq_hz = gr.Slider(0.5, 20.0, value=3.0, step=0.5, label="Частота f (Гц)")
                    amp_m = gr.Slider(0.001, 0.025, value=0.005, step=0.001, label="Амплитуда A (м)")
                    asymmetry = gr.Slider(0.0, 10.0, value=5.0, step=0.1, label="Асимметрия хода (гладкий 1 пик)")
                    wavelength = gr.Slider(0.3, 3.0, value=0.85, step=0.05, label="Длина волны (доли L)")
                    attack_deg = gr.Slider(-45, 45, value=0.0, step=5.0, label="Угол атаки (°)")
                    slide_deg = gr.Slider(-90, 90, value=0.0, step=5.0, label="Режим: 0° взмах / 90° волна")
                with gr.Column():
                    gr.Markdown("#### Среда и динамика (СИ)")
                    rho_phys = gr.Number(value=998.0, label="Плотность среды ρ (кг/м³)")
                    nu_phys = gr.Number(value=1.004e-6, label="Кинем. вязкость ν (м²/с)")
                    mass_kg = gr.Number(value=0.25, label="Масса аппарата m (кг)")
                    inflow_mps = gr.Slider(0.0, 0.5, value=0.0, step=0.01, label="Набегающий поток U∞ (м/с)")
                    gravity_mps2 = gr.Number(value=0.0, label="Гравитация g (м/с²)")
                    buoyancy_mps2 = gr.Number(value=0.0, label="Уск. плавучести (м/с²)")
                    yaw_torque = gr.Number(value=0.0, label="Упр. момент (Н·м)")
                    tau_target = gr.Slider(0.52, 0.95, value=0.58, step=0.01, label="Целевой τ LBM")
                    max_lat_ma = gr.Slider(0.08, 0.30, value=0.20, step=0.01, label="Лимит Ma_lat")

            btn = gr.Button("ЗАПУСТИТЬ РАСЧЁТ (СИ)", variant="primary")

        btn.click(
            run_lbm_si,
            inputs=[
                steps, grid_n, mode, chord_m, span_m, rho_phys, nu_phys,
                mass_kg, gravity_mps2, buoyancy_mps2, inflow_mps, attack_deg,
                slide_deg, yaw_torque, freq_hz, amp_m, asymmetry, wavelength,
                tau_target, max_lat_ma, use_corr, vis_mode
            ],
            outputs=[video_out, diag_out, summary_out]
        )
    return demo


if __name__ == "__main__" and HAS_GRADIO:
    demo = build_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Base(),
        css="""
            body {background-color: #121212; color: #d0d0d0; font-family: monospace;}
            .gradio-container {max-width: 1120px !important; margin: 0 auto;}
            .square-video-box {width: 100% !important; max-width: 480px !important; aspect-ratio: 1 / 1 !important;}
            .border-class {border: 1px solid #262626; background-color: #1c1c1c; padding: 15px; border-radius: 4px;}
            footer {display: none !important;}
        """
    )
