import tempfile
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Polygon, Rectangle
from matplotlib.colors import LinearSegmentedColormap
import gradio as gr


# ============================================================
# CONSTANTS & VLEO / MHD ENVIRONMENT PRESETS
# ============================================================

MHD_GAMMA = 5.0 / 3.0
BOX_X = 6.0
BOX_Y = 3.375  # 16:9 physics panel inside 9:16 vertical Reels frame
HULL_LENGTH = 2.40
HULL_HALF_LEN = 0.5 * HULL_LENGTH
HULL_R_MAX = 0.15        # vertical cross-section height H = 2 * r_max = 0.30
HULL_CAP_START = 0.80
HULL_INIT_X = BOX_X / 2.0
HULL_INIT_Y = BOX_Y / 2.0

MAX_AMPLITUDE = 0.25
MHD_NX, MHD_NY = 112, 63

ENV_PRESETS = {
    "Ионосфера Земли (VLEO, 10⁶ см⁻³, 30 мкТл)": {
        "rho0": 0.60, "p0": 0.30, "b0": 0.45, "di_over_L": 0.456,
    },
    "MPD-сопло (10¹⁴ см⁻³, 50 мТл)": {
        "rho0": 1.00, "p0": 0.15, "b0": 0.90, "di_over_L": 0.0456,
    },
    "Геликон / инжекция (10¹² см⁻³, 5 мТл)": {
        "rho0": 1.00, "p0": 0.40, "b0": 0.65, "di_over_L": 0.114,
    },
    "LISM / LIC (0.3 см⁻³, 0.3 нТл)": {
        "rho0": 0.30, "p0": 0.90, "b0": 0.22, "di_over_L": 832.0,
    },
}
DEFAULT_ENV = "Ионосфера Земли (VLEO, 10⁶ см⁻³, 30 мкТл)"

# Colormaps
CMAP_JZ = LinearSegmentedColormap.from_list(
    "vleo_jz",
    [
        (0.00, "#000000"),
        (0.16, "#061026"),
        (0.36, "#0e4b96"),
        (0.58, "#06b6d4"),
        (0.78, "#a855f7"),
        (0.92, "#fde047"),
        (1.00, "#ffffff"),
    ],
    N=256,
)
CMAP_ION_FLOW = LinearSegmentedColormap.from_list(
    "vleo_ion_flow",
    [
        (0.00, "#000000"),
        (0.14, "#29050e"),
        (0.30, "#5c112c"),
        (0.48, "#2e145e"),
        (0.66, "#16358c"),
        (0.84, "#3b76d6"),
        (0.95, "#a8cbff"),
        (1.00, "#f5f9ff"),
    ],
    N=256,
)
CMAP_ION_COCOON = LinearSegmentedColormap.from_list(
    "vleo_ion_cocoon",
    [
        (0.00, "#000000"),
        (0.15, "#2b0812"),
        (0.32, "#19382c"),
        (0.52, "#1e1a54"),
        (0.72, "#153ba3"),
        (0.86, "#1d82db"),
        (0.95, "#85ecff"),
        (1.00, "#ffffff"),
    ],
    N=256,
)
CMAP_VELOCITY = LinearSegmentedColormap.from_list(
    "vleo_vel",
    [
        (0.00, "#020617"),
        (0.22, "#0c4a6e"),
        (0.48, "#06b6d4"),
        (0.74, "#22c55e"),
        (0.90, "#fde047"),
        (1.00, "#f97316"),
    ],
    N=256,
)
CMAP_PRESSURE = LinearSegmentedColormap.from_list(
    "vleo_press",
    [
        (0.00, "#1d4ed8"),
        (0.30, "#0f172a"),
        (0.50, "#000000"),
        (0.70, "#7c2d12"),
        (1.00, "#facc15"),
    ],
    N=256,
)

# Color tokens
BG = "#000000"
COL_DUCT = "#38bdf8"
COL_EXT = "#34d399"
COL_TEXT = "#f8fafc"
COL_MUTED = "#94a3b8"
COL_POS = "#fb7185"
COL_NEG = "#60a5fa"


# ============================================================
# GEOMETRY & 2D COMPRESSIBLE RESISTIVE MHD SOLVER
# ============================================================

def _capsule_radius_profile(x_norm: np.ndarray, r_max: float = HULL_R_MAX, cap_start: float = HULL_CAP_START) -> np.ndarray:
    abs_x = np.abs(x_norm)
    cap_t = np.clip((abs_x - cap_start) / max(1.0 - cap_start, 1e-6), 0.0, 1.0)
    return np.where(abs_x < cap_start, r_max, r_max * np.sqrt(np.maximum(0.0, 1.0 - cap_t ** 2)))


def _fast_speed(rho, p, bx, by, bn):
    cs2 = np.maximum(MHD_GAMMA * p / np.maximum(rho, 1e-8), 1e-8)
    va2 = (bx * bx + by * by) / np.maximum(rho, 1e-8)
    van2 = (bn * bn) / np.maximum(rho, 1e-8)
    s = cs2 + va2
    disc = np.maximum(0.0, s * s - 4.0 * cs2 * van2)
    return np.sqrt(0.5 * (s + np.sqrt(disc)))


def _prim_to_cons(rho, vx, vy, p, bx, by):
    et = p / (MHD_GAMMA - 1.0) + 0.5 * rho * (vx * vx + vy * vy) + 0.5 * (bx * bx + by * by)
    return np.stack([rho, rho * vx, rho * vy, et, bx, by], axis=0)


def _cons_to_prim(U, rho_floor=1e-4, p_floor=1e-4):
    rho = np.maximum(U[0], rho_floor)
    vx = U[1] / rho
    vy = U[2] / rho
    bx = U[4]
    by = U[5]
    p = np.maximum((U[3] - 0.5 * rho * (vx * vx + vy * vy) - 0.5 * (bx * bx + by * by)) * (MHD_GAMMA - 1.0), p_floor)
    return rho, vx, vy, p, bx, by


def _flux_x(U):
    rho, vx, vy, p, bx, by = _cons_to_prim(U)
    ptot = p + 0.5 * (bx * bx + by * by)
    vb = vx * bx + vy * by
    return np.stack([
        rho * vx,
        rho * vx * vx + ptot - bx * bx,
        rho * vx * vy - bx * by,
        (U[3] + ptot) * vx - bx * vb,
        np.zeros_like(bx),
        vx * by - vy * bx,
    ], axis=0)


def _flux_y(U):
    rho, vx, vy, p, bx, by = _cons_to_prim(U)
    ptot = p + 0.5 * (bx * bx + by * by)
    vb = vx * bx + vy * by
    return np.stack([
        rho * vy,
        rho * vx * vy - by * bx,
        rho * vy * vy + ptot - by * by,
        (U[3] + ptot) * vy - by * vb,
        vy * bx - vx * by,
        np.zeros_like(by),
    ], axis=0)


def _rusanov_step(U, dx, dy, dt):
    Ux_pad = np.pad(U, ((0, 0), (1, 1), (0, 0)), mode="edge")
    Fx_pad = _flux_x(Ux_pad)
    rho_p, vx_p, vy_p, p_p, bx_p, by_p = _cons_to_prim(Ux_pad)
    cfx = np.abs(vx_p) + _fast_speed(rho_p, p_p, bx_p, by_p, bx_p)
    amax_x = np.maximum(cfx[:-1, :], cfx[1:, :])
    Fx = 0.5 * (Fx_pad[:, :-1, :] + Fx_pad[:, 1:, :]) - 0.5 * amax_x[None] * (Ux_pad[:, 1:, :] - Ux_pad[:, :-1, :])

    Uy_pad = np.pad(U, ((0, 0), (0, 0), (1, 1)), mode="edge")
    Fy_pad = _flux_y(Uy_pad)
    rho_p, vx_p, vy_p, p_p, bx_p, by_p = _cons_to_prim(Uy_pad)
    cfy = np.abs(vy_p) + _fast_speed(rho_p, p_p, bx_p, by_p, by_p)
    amax_y = np.maximum(cfy[:, :-1], cfy[:, 1:])
    Fy = 0.5 * (Fy_pad[:, :, :-1] + Fy_pad[:, :, 1:]) - 0.5 * amax_y[None] * (Uy_pad[:, :, 1:] - Uy_pad[:, :, :-1])

    return U - (dt / dx) * (Fx[:, 1:, :] - Fx[:, :-1, :]) - (dt / dy) * (Fy[:, :, 1:] - Fy[:, :, :-1])


def _resistive_and_clean(U, psi, dx, dy, dt, eta, ch):
    bx, by = U[4], U[5]
    bx_p = np.pad(bx, 1, mode="edge")
    by_p = np.pad(by, 1, mode="edge")
    jz = (by_p[2:, 1:-1] - by_p[:-2, 1:-1]) / (2.0 * dx) - (bx_p[1:-1, 2:] - bx_p[1:-1, :-2]) / (2.0 * dy)
    if eta > 0.0:
        lap_bx = (bx_p[2:, 1:-1] - 2.0 * bx + bx_p[:-2, 1:-1]) / (dx * dx) + (bx_p[1:-1, 2:] - 2.0 * bx + bx_p[1:-1, :-2]) / (dy * dy)
        lap_by = (by_p[2:, 1:-1] - 2.0 * by + by_p[:-2, 1:-1]) / (dx * dx) + (by_p[1:-1, 2:] - 2.0 * by + by_p[1:-1, :-2]) / (dy * dy)
        dbx = dt * eta * lap_bx
        dby = dt * eta * lap_by
        # Exact midpoint magnetic-energy balance: internal energy gains strictly dt * eta * jz^2
        U[4] += dbx
        U[5] += dby
        U[3] += dt * eta * (jz * jz) + (bx * dbx + by * dby) + 0.5 * (dbx * dbx + dby * dby)

    divB = (bx_p[2:, 1:-1] - bx_p[:-2, 1:-1]) / (2.0 * dx) + (by_p[1:-1, 2:] - by_p[1:-1, :-2]) / (2.0 * dy)
    psi_p = np.pad(psi, 1, mode="edge")
    dpsi_dx = (psi_p[2:, 1:-1] - psi_p[:-2, 1:-1]) / (2.0 * dx)
    dpsi_dy = (psi_p[1:-1, 2:] - psi_p[1:-1, :-2]) / (2.0 * dy)
    dbx_c = -dt * dpsi_dx
    dby_c = -dt * dpsi_dy
    bx_cur, by_cur = U[4], U[5]
    U[4] += dbx_c
    U[5] += dby_c
    U[3] += (bx_cur * dbx_c + by_cur * dby_c) + 0.5 * (dbx_c * dbx_c + dby_c * dby_c)
    damp = float(np.exp(-dt * (ch / 0.18)))
    psi_new = (psi - dt * (ch * ch) * divB) * damp
    return U, psi_new, jz


def _compute_az_flux(bx_tn: np.ndarray, by_tn: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Computes exact 2D magnetic flux function A_z (contours = flicker-free B-field lines)."""
    az = np.zeros_like(bx_tn, dtype=float)
    az[0, 1:] = -np.cumsum(0.5 * (by_tn[0, :-1] + by_tn[0, 1:]) * dx)
    az[1:, :] = az[0:1, :] + np.cumsum(0.5 * (bx_tn[:-1, :] + bx_tn[1:, :]) * dy, axis=0)
    return az


def _sample_grid_bilinear(field_tn: np.ndarray, px: np.ndarray, py: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Bilinearly interpolates (NY, NX) grid at particle coordinates (px, py)."""
    ny, nx = field_tn.shape
    fx = np.clip(px / dx - 0.5, 0.0, nx - 1.001)
    fy = np.clip(py / dy - 0.5, 0.0, ny - 1.001)
    ix = fx.astype(int)
    iy = fy.astype(int)
    tx = fx - ix
    ty = fy - iy
    v00 = field_tn[iy, ix]
    v10 = field_tn[iy, ix + 1]
    v01 = field_tn[iy + 1, ix]
    v11 = field_tn[iy + 1, ix + 1]
    return (1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v10 + (1 - tx) * ty * v01 + tx * ty * v11


def simulate_mhd_engine(
    kind: str,
    env_name: str,
    v_inflow: float,
    eta: float,
    charge_strength: float,
    frequency: float,
    wavelength: float,
    wall_friction: float,
    passive_resonator: bool,
    res_omega_ratio: float,
    res_damping: float,
    n_medium_particles: int,
    medium_temp: float,
    t_end: float,
    n_frames: int,
    seed: int = 7,
):
    """
    Runs either 'duct' or 'external' in wind-tunnel mode with real 2D resistive MHD
    and advected medium particles (ions/electrons). `charge_strength` scales the
    electrode/surface dipole force and magnetic drive directly without adding nodes.
    """
    preset = ENV_PRESETS.get(env_name, ENV_PRESETS[DEFAULT_ENV])
    rho0, p0, b0 = float(preset["rho0"]), float(preset["p0"]), float(preset["b0"])
    dx = BOX_X / MHD_NX
    dy = BOX_Y / MHD_NY
    dA = dx * dy
    xs = (np.arange(MHD_NX) + 0.5) * dx
    ys = (np.arange(MHD_NY) + 0.5) * dy
    X_GRID, Y_GRID = np.meshgrid(xs, ys, indexing="ij")
    X_LOC = X_GRID - HULL_INIT_X
    Y_LOC = Y_GRID - HULL_INIT_Y

    rho = np.full((MHD_NX, MHD_NY), rho0)
    vx = np.full((MHD_NX, MHD_NY), float(v_inflow))
    vy = np.zeros((MHD_NX, MHD_NY))
    p = np.full((MHD_NX, MHD_NY), p0)
    bx = np.full((MHD_NX, MHD_NY), b0)
    by = np.zeros((MHD_NX, MHD_NY))
    U = _prim_to_cons(rho, vx, vy, p, bx, by)
    psi = np.zeros((MHD_NX, MHD_NY))

    in_x = np.abs(X_LOC) <= HULL_HALF_LEN
    intake_mask = in_x & (np.abs(Y_LOC) <= HULL_R_MAX)
    wall_top = in_x & (np.abs(Y_LOC - (HULL_R_MAX + 0.5 * dy)) <= 0.55 * dy)
    wall_bot = in_x & (np.abs(Y_LOC + (HULL_R_MAX + 0.5 * dy)) <= 0.55 * dy)
    duct_wall_mask = wall_top | wall_bot

    i_left = max(1, int(round((HULL_INIT_X - HULL_HALF_LEN - 0.35) / dx)))
    i_right = min(MHD_NX - 2, int(round((HULL_INIT_X + HULL_HALF_LEN + 0.35) / dx)))
    j_bot = max(1, int(round((HULL_INIT_Y - HULL_R_MAX - 0.55) / dy)))
    j_top = min(MHD_NY - 2, int(round((HULL_INIT_Y + HULL_R_MAX + 0.55) / dy)))
    i_exit = min(MHD_NX - 2, int(round((HULL_INIT_X + HULL_HALF_LEN) / dx)))
    j_duct = np.where(np.abs(ys - HULL_INIT_Y) <= HULL_R_MAX)[0]

    # Charge strength scales drive cleanly without changing internal/electrode node counts
    q_scale = float(np.clip(charge_strength, 0.05, 4.0))
    amp_f = 0.85 * q_scale
    amp_b = 1.25 * q_scale
    omega_d = 2.0 * np.pi * max(float(frequency), 0.01)
    k_spatial = 2.0 * np.pi / max(float(wavelength), 0.25)
    k_world = k_spatial / (2.0 * HULL_HALF_LEN)
    s_coord = np.clip((X_LOC + HULL_HALF_LEN) / (2.0 * HULL_HALF_LEN), 0.0, 1.0)
    xn_grid = 2.0 * s_coord - 1.0
    sig_y_ext = max(HULL_R_MAX * 1.35, 0.16)
    env_duct = np.where(intake_mask, 1.0, 0.0) * np.exp(-((X_LOC / (HULL_HALF_LEN * 0.98)) ** 8))

    # Passive 2-mode elastic resonator state
    q1 = q2 = dq1 = dq2 = 0.0
    omega_0 = max(0.05, float(res_omega_ratio)) * omega_d
    zeta = float(np.clip(res_damping, 0.02, 1.5))
    m_eff = 1.4
    q_max = 0.09 * MAX_AMPLITUDE * 1.8

    # Real advected medium particles (ions/electrons) — independent of hull nodes!
    n_p = max(0, int(n_medium_particles))
    rng = np.random.default_rng(int(seed) + (101 if kind == "duct" else 202))
    px = rng.uniform(0.0, BOX_X, n_p)
    py = rng.uniform(0.55, BOX_Y - 0.55, n_p)
    v_th = float(np.sqrt(max(0.0, float(medium_temp)) * 4.0))

    dt_frame = float(t_end) / max(int(n_frames), 1)
    next_ft = 0.0
    t = 0.0
    frames = []
    win_ft, win_pin, win_dv, win_ind_num, win_ind_den, win_wd = [], [], [], [], [], []
    wf = max(0.0, float(wall_friction))
    eta_val = max(0.0, float(eta))

    while t < t_end - 1e-9:
        rho_c, vx_c, vy_c, p_c, bx_c, by_c = _cons_to_prim(U, rho_floor=0.05 * rho0, p_floor=0.05 * p0)
        cfx = np.abs(vx_c) + _fast_speed(rho_c, p_c, bx_c, by_c, bx_c)
        cfy = np.abs(vy_c) + _fast_speed(rho_c, p_c, bx_c, by_c, by_c)
        ch = float(max(np.max(cfx), np.max(cfy), 1e-3))
        dt_hyp = 0.26 * min(dx, dy) / ch
        dt_res = (0.18 * min(dx, dy) ** 2 / eta_val) if eta_val > 0.0 else 1e9
        dt = min(dt_hyp, dt_res, t_end - t)
        if len(frames) < n_frames and t < next_ft:
            dt = min(dt, max(1e-5, next_ft - t))
        if dt <= 1e-7:
            break

        phase = omega_d * t
        trav = np.sin(phase - k_world * (X_LOC + HULL_HALF_LEN))
        plug = np.clip(trav, 0.0, 1.0) ** 2

        if kind == "duct":
            fx_drv = amp_f * env_duct * (0.65 + 0.35 * plug)
            fy_drv = np.zeros_like(fx_drv)
            az_drv = amp_b * HULL_R_MAX * env_duct * (0.5 + 0.5 * trav) * (Y_LOC / max(HULL_R_MAX, 1e-6))
        else:
            if passive_resonator:
                j_up = int(np.argmin(np.abs(ys - (HULL_INIT_Y + HULL_R_MAX))))
                j_lo = int(np.argmin(np.abs(ys - (HULL_INIT_Y - HULL_R_MAX))))
                i_cap = np.where(np.abs(xs - HULL_INIT_X) <= HULL_HALF_LEN)[0]
                s_cap = np.clip((xs[i_cap] - (HULL_INIT_X - HULL_HALF_LEN)) / (2.0 * HULL_HALF_LEN), 0.0, 1.0)
                xn_cap = 2.0 * s_cap - 1.0
                env_cap = np.maximum(0.0, 1.0 - xn_cap ** 2)
                ptot_up = p_c[i_cap, j_up] + 0.5 * (bx_c[i_cap, j_up] ** 2 + by_c[i_cap, j_up] ** 2)
                ptot_lo = p_c[i_cap, j_lo] + 0.5 * (bx_c[i_cap, j_lo] ** 2 + by_c[i_cap, j_lo] ** 2)
                p_rad = 0.5 * (ptot_up + ptot_lo) - (p0 + 0.5 * b0 ** 2)
                Q1 = float(np.sum(p_rad * env_cap * np.cos(k_spatial * s_cap)) * dx)
                Q2 = float(np.sum(p_rad * env_cap * np.sin(k_spatial * s_cap)) * dx)
                a1 = (Q1 - 2.0 * zeta * m_eff * omega_0 * dq1 - m_eff * (omega_0 ** 2) * q1) / m_eff
                a2 = (Q2 - 2.0 * zeta * m_eff * omega_0 * dq2 - m_eff * (omega_0 ** 2) * q2) / m_eff
                dq1 += a1 * dt; dq2 += a2 * dt
                q1 += dq1 * dt; q2 += dq2 * dt
                q_mag = float(np.hypot(q1, q2))
                if q_mag > q_max:
                    sc = q_max / q_mag
                    q1 *= sc; q2 *= sc; dq1 *= sc; dq2 *= sc
            else:
                q1 = q2 = 0.0

            dr_grid = np.maximum(0.0, 1.0 - xn_grid ** 2) * (
                q1 * np.cos(k_spatial * s_coord) + q2 * np.sin(k_spatial * s_coord)
            )
            r_eff_loc = np.maximum(0.06, HULL_R_MAX + dr_grid)
            env_ext = np.exp(-((np.maximum(0.0, np.abs(Y_LOC) - 0.5 * r_eff_loc) / sig_y_ext) ** 2)) * np.exp(-((X_LOC / (HULL_HALF_LEN * 0.96)) ** 4))
            fx_drv = amp_f * env_ext * plug
            fy_drv = -0.45 * amp_f * env_ext * np.tanh(Y_LOC / sig_y_ext) * trav
            az_drv = amp_b * max(HULL_HALF_LEN * 0.22, 0.16) * env_ext * plug * np.tanh(Y_LOC / sig_y_ext)

        # Divergence-free magnetic drive: dB = curl(dA_z z_hat)
        az_p = np.pad(az_drv, 1, mode="edge")
        dbx_drv = (az_p[1:-1, 2:] - az_p[1:-1, :-2]) / (2.0 * dy)
        dby_drv = -(az_p[2:, 1:-1] - az_p[:-2, 1:-1]) / (2.0 * dx)

        U = _rusanov_step(U, dx, dy, dt)
        U, psi, jz = _resistive_and_clean(U, psi, dx, dy, dt, eta_val, ch)

        rho_f, vx_f, vy_f, _, bx_f, by_f = _cons_to_prim(U, rho_floor=0.05 * rho0, p_floor=0.05 * p0)
        dpx = dt * fx_drv
        dpy = dt * fy_drv
        de_mech = (vx_f * dpx + vy_f * dpy) + 0.5 * (dpx * dpx + dpy * dpy) / rho_f
        U[1] += dpx
        U[2] += dpy
        U[3] += de_mech

        rate_b = dt * 1.5
        dbx = rate_b * dbx_drv
        dby = rate_b * dby_drv
        de_mag = (bx_f * dbx + by_f * dby) + 0.5 * (dbx * dbx + dby * dby)
        U[4] += dbx
        U[5] += dby
        U[3] += de_mag

        drag_wall = 0.0
        if kind == "duct":
            rho_w, vx_w, vy_w, p_w, bx_w, by_w = _cons_to_prim(U, rho_floor=0.05 * rho0, p_floor=0.05 * p0)
            vx_old = vx_w[duct_wall_mask].copy()
            damp_w = float(np.exp(-dt * wf)) if wf > 0.0 else 1.0
            vx_new = vx_old * damp_w
            drag_wall = float(np.sum(rho_w[duct_wall_mask] * (vx_old - vx_new)) * dA / dt)
            U[1][duct_wall_mask] = rho_w[duct_wall_mask] * vx_new
            U[2][duct_wall_mask] = 0.0
            U[3][duct_wall_mask] = (
                p_w[duct_wall_mask] / (MHD_GAMMA - 1.0)
                + 0.5 * rho_w[duct_wall_mask] * (vx_new ** 2)
                + 0.5 * (bx_w[duct_wall_mask] ** 2 + by_w[duct_wall_mask] ** 2)
            )

        # Inflow boundary (left)
        U[0, 0, :] = rho0
        U[1, 0, :] = rho0 * float(v_inflow)
        U[2, 0, :] = 0.0
        U[4, 0, :] = b0
        U[5, 0, :] = 0.0
        U[3, 0, :] = p0 / (MHD_GAMMA - 1.0) + 0.5 * rho0 * float(v_inflow) ** 2 + 0.5 * b0 ** 2

        rho_c, vx_c, vy_c, p_c, bx_c, by_c = _cons_to_prim(U, rho_floor=0.05 * rho0, p_floor=0.05 * p0)
        U = _prim_to_cons(rho_c, vx_c, vy_c, p_c, bx_c, by_c)
        t += dt

        # Advect medium tracer particles with real MHD velocity field + thermal noise
        if n_p > 0:
            vx_tn = vx_c.T
            vy_tn = vy_c.T
            pvx = _sample_grid_bilinear(vx_tn, px, py, dx, dy)
            pvy = _sample_grid_bilinear(vy_tn, px, py, dx, dy)
            if v_th > 0.0:
                pvx = pvx + rng.normal(0.0, v_th, n_p)
                pvy = pvy + rng.normal(0.0, v_th, n_p)
            px = px + pvx * dt
            py = py + pvy * dt
            # Respawn particles that exit left/right
            resp_out = (px >= BOX_X) | (px < 0.0) | (py < 0.52) | (py > BOX_Y - 0.52)
            if np.any(resp_out):
                cnt = int(np.sum(resp_out))
                px[resp_out] = rng.uniform(0.02, 0.25, cnt)
                py[resp_out] = rng.uniform(0.55, BOX_Y - 0.55, cnt)
            # Keep external particles outside capsule interior
            if kind != "duct":
                in_x_p = np.abs(px - HULL_INIT_X) <= HULL_HALF_LEN
                if np.any(in_x_p):
                    xn_p = np.clip((px[in_x_p] - HULL_INIT_X) / HULL_HALF_LEN, -1.0, 1.0)
                    r_p = _capsule_radius_profile(xn_p) + 0.02
                    dy_p = py[in_x_p] - HULL_INIT_Y
                    hit = np.abs(dy_p) < r_p
                    if np.any(hit):
                        idx_hit = np.where(in_x_p)[0][hit]
                        sgn = np.where(py[idx_hit] >= HULL_INIT_Y, 1.0, -1.0)
                        py[idx_hit] = HULL_INIT_Y + sgn * r_p[hit]

        # Cumulative cycle-averaged telemetry
        fg = float(
            np.sum(rho_c[i_right, j_bot:j_top + 1] * vx_c[i_right, j_bot:j_top + 1] ** 2 + p_c[i_right, j_bot:j_top + 1]) * dy
            - np.sum(rho_c[i_left, j_bot:j_top + 1] * vx_c[i_left, j_bot:j_top + 1] ** 2 + p_c[i_left, j_bot:j_top + 1]) * dy
            + np.sum(rho_c[i_left:i_right + 1, j_top] * vx_c[i_left:i_right + 1, j_top] * vy_c[i_left:i_right + 1, j_top]) * dx
            - np.sum(rho_c[i_left:i_right + 1, j_bot] * vx_c[i_left:i_right + 1, j_bot] * vy_c[i_left:i_right + 1, j_bot]) * dx
        )
        fm = float(
            np.sum(0.5 * (by_c[i_right, j_bot:j_top + 1] ** 2 - bx_c[i_right, j_bot:j_top + 1] ** 2)) * dy
            - np.sum(0.5 * (by_c[i_left, j_bot:j_top + 1] ** 2 - bx_c[i_left, j_bot:j_top + 1] ** 2)) * dy
            + np.sum(-bx_c[i_left:i_right + 1, j_top] * by_c[i_left:i_right + 1, j_top]) * dx
            - np.sum(-bx_c[i_left:i_right + 1, j_bot] * by_c[i_left:i_right + 1, j_bot]) * dx
        )
        ft = fg + fm
        p_m = float(np.sum(np.abs(de_mech)) * dA / dt)
        p_b = float(np.sum(np.abs(de_mag)) * dA / dt)
        p_o = float(np.sum(eta_val * (jz * jz)) * dA)
        p_in = max(p_m + p_b + p_o, 1e-6)
        dv_ex = float(np.mean(vx_c[i_exit, j_duct])) - float(v_inflow)
        p_dens = (np.abs(de_mech) + np.abs(de_mag)) / dt

        win_ft.append(ft)
        win_pin.append(p_in)
        win_dv.append(dv_ex)
        win_ind_num.append(float(np.sum(p_dens[intake_mask])))
        win_ind_den.append(float(np.sum(p_dens)))
        win_wd.append(drag_wall)

        s_ft = float(np.mean(win_ft))
        s_pin = float(np.mean(win_pin))
        s_tp = s_ft / max(s_pin, 1e-6)
        s_dv = float(np.mean(win_dv))
        s_ind = 100.0 * (sum(win_ind_num) / max(sum(win_ind_den), 1e-12))
        s_wd = float(np.mean(win_wd))

        if len(frames) < n_frames and t >= next_ft - 1e-9:
            bx_tn = bx_c.T.astype(np.float32)
            by_tn = by_c.T.astype(np.float32)
            az_tn = _compute_az_flux(bx_tn, by_tn, dx, dy).astype(np.float32)
            frames.append({
                "t": t,
                "phase": phase,
                "jz": np.abs(jz).T.astype(np.float32),
                "rho": rho_c.T.astype(np.float32),
                "vel_mag": np.hypot(vx_c, vy_c).T.astype(np.float32),
                "p_diff": (p_c - p0).T.astype(np.float32),
                "az": az_tn,
                "px": px.copy().astype(np.float32),
                "py": py.copy().astype(np.float32),
                "f_tot": s_ft,
                "p_in": s_pin,
                "tp": s_tp,
                "dv_ex": s_dv,
                "in_duct_pct": s_ind,
                "wall_drag": s_wd,
                "q1": q1,
                "q2": q2,
                "q_amp": float(np.hypot(q1, q2)),
                "rho0": rho0,
                "v_inf": float(v_inflow),
            })
            next_ft += dt_frame

    while len(frames) < n_frames:
        frames.append(frames[-1])
    return frames


def _select_bg_field(fr: dict, bg_mode: str, brightness: float, is_duct: bool):
    gain = max(0.05, float(brightness))
    if bg_mode == "Off (Black Space)":
        return None, CMAP_JZ, 0.0, 1.0
    if bg_mode == "Ion Flow (Density & Flux)":
        raw = np.abs(fr["rho"] - fr["rho0"]) * 2.2 + 0.55 * fr["jz"]
        data = np.tanh(raw * gain * 0.9)
        return data, CMAP_ION_FLOW, 0.0, 1.0
    if bg_mode == "Ion Cocoon (Near-Hull Glow)":
        ny, nx = fr["jz"].shape
        xs = (np.arange(nx) + 0.5) * (BOX_X / nx)
        ys = (np.arange(ny) + 0.5) * (BOX_Y / ny)
        XX, YY = np.meshgrid(xs, ys)
        if is_duct:
            dist = np.abs(np.abs(YY - HULL_INIT_Y) - HULL_R_MAX)
            in_x = np.maximum(0.0, np.abs(XX - HULL_INIT_X) - HULL_HALF_LEN)
            d_eff = np.hypot(dist, in_x)
        else:
            in_x = np.maximum(0.0, np.abs(XX - HULL_INIT_X) - HULL_HALF_LEN)
            d_y = np.maximum(0.0, np.abs(YY - HULL_INIT_Y) - HULL_R_MAX)
            d_eff = np.hypot(d_y, in_x)
        env = np.exp(-d_eff / 0.34)
        data = np.tanh(env * (0.45 + 1.25 * fr["jz"]) * gain)
        return data, CMAP_ION_COCOON, 0.0, 1.0
    if bg_mode == "Velocity Field (|v|)":
        data = fr["vel_mag"] * gain
        return data, CMAP_VELOCITY, max(0.0, fr["v_inf"] * 0.5), max(fr["v_inf"] * 1.9, 0.8)
    if bg_mode == "Pressure (p - p0)":
        data = fr["p_diff"] * gain
        lim = max(float(np.percentile(np.abs(data), 99.0)), 0.08)
        return data, CMAP_PRESSURE, -lim, lim
    # Default: MHD Reconnection (|Jz|)
    data = fr["jz"] * gain
    return data, CMAP_JZ, 0.0, max(float(np.percentile(data, 99.2)), 0.35)


# ============================================================
# VERTICAL 9:16 REELS RENDERER
# ============================================================

def generate_reels_video(
    env_name: str,
    duration_sec: float,
    frames_count: int,
    fps: int,
    v_inflow: float,
    n_medium_particles: int,
    medium_temp: float,
    charge_strength: float,
    frequency: float,
    wavelength: float,
    eta: float,
    wall_friction: float,
    passive_resonator: bool,
    res_omega_ratio: float,
    res_damping: float,
    bg_field_mode: str,
    show_b_contours: bool,
    show_electrodes: bool,
    show_capsule_metal: bool,
    show_particles: bool,
    show_stars: bool,
    brightness: float,
):
    n_frames = max(20, int(frames_count))
    fps_val = max(10, int(fps))
    t_end = max(0.8, float(duration_sec))
    dx = BOX_X / MHD_NX
    dy = BOX_Y / MHD_NY
    xs = (np.arange(MHD_NX) + 0.5) * dx
    ys = (np.arange(MHD_NY) + 0.5) * dy

    duct_frames = simulate_mhd_engine(
        kind="duct", env_name=env_name, v_inflow=v_inflow, eta=eta,
        charge_strength=charge_strength, frequency=frequency, wavelength=wavelength,
        wall_friction=wall_friction, passive_resonator=False,
        res_omega_ratio=res_omega_ratio, res_damping=res_damping,
        n_medium_particles=n_medium_particles, medium_temp=medium_temp,
        t_end=t_end, n_frames=n_frames,
    )
    ext_frames = simulate_mhd_engine(
        kind="external", env_name=env_name, v_inflow=v_inflow, eta=eta,
        charge_strength=charge_strength, frequency=frequency, wavelength=wavelength,
        wall_friction=0.0, passive_resonator=bool(passive_resonator),
        res_omega_ratio=res_omega_ratio, res_damping=res_damping,
        n_medium_particles=n_medium_particles, medium_temp=medium_temp,
        t_end=t_end, n_frames=n_frames,
    )

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(7.2, 12.8), dpi=100, facecolor=BG)

    fig.text(
        0.50, 0.946, "ELECTRIC PROPULSION FOR VLEO",
        ha="center", va="center", fontsize=17.5, fontweight="bold",
        color=COL_TEXT, family="DejaVu Sans",
    )
    fig.text(
        0.50, 0.916, "Very Low Earth Orbit  •  Wind-Tunnel MHD Comparison",
        ha="center", va="center", fontsize=10.5, color=COL_MUTED, family="DejaVu Sans",
    )
    fig.text(
        0.50, 0.892, f"Field: {bg_field_mode}  •  Charge ×{float(charge_strength):.2f}  •  λ = {float(wavelength):.1f} L",
        ha="center", va="center", fontsize=8.8, color="#64748b", family="DejaVu Sans",
    )
    ax_div = fig.add_axes([0.08, 0.876, 0.84, 0.002], facecolor="#1e293b")
    ax_div.set_axis_off()

    # Top panel: Ducted MHD
    ax_duct = fig.add_axes([0.04, 0.595, 0.92, 0.258], facecolor=BG)
    ax_duct.set_xlim(0.0, BOX_X); ax_duct.set_ylim(0.55, BOX_Y - 0.55)
    ax_duct.set_aspect("equal"); ax_duct.set_xticks([]); ax_duct.set_yticks([])
    for sp in ax_duct.spines.values():
        sp.set_edgecolor("#1e3a5f"); sp.set_linewidth(1.4)
    fig.text(0.052, 0.861, "01  CLASSICAL DUCTED MHD", fontsize=10.5, fontweight="bold", color=COL_DUCT, va="center")
    fig.text(0.948, 0.861, "INTAKE H = 0.30", fontsize=8.8, color=COL_MUTED, ha="right", va="center")

    # Bottom panel: External Peristaltic
    ax_ext = fig.add_axes([0.04, 0.312, 0.92, 0.258], facecolor=BG)
    ax_ext.set_xlim(0.0, BOX_X); ax_ext.set_ylim(0.55, BOX_Y - 0.55)
    ax_ext.set_aspect("equal"); ax_ext.set_xticks([]); ax_ext.set_yticks([])
    for sp in ax_ext.spines.values():
        sp.set_edgecolor("#134e4a"); sp.set_linewidth(1.4)
    ext_title = "02  EXTERNAL PERISTALTIC + RESONATOR" if passive_resonator else "02  EXTERNAL PERISTALTIC (RIGID)"
    fig.text(0.052, 0.578, ext_title, fontsize=10.5, fontweight="bold", color=COL_EXT, va="center")
    fig.text(0.948, 0.578, f"λ = {float(wavelength):.1f} L  •  v = {float(v_inflow):.2f}", fontsize=8.8, color=COL_MUTED, ha="right", va="center")

    for ax_p in (ax_duct, ax_ext):
        ax_p.text(0.18, HULL_INIT_Y + 0.88, "FLOW →", color="#94a3b8", fontsize=8.5, fontweight="bold", alpha=0.72, zorder=15)

    # Background stars
    star_rng = np.random.default_rng(777)
    st_x0 = star_rng.uniform(0.0, BOX_X, 55)
    st_y0 = star_rng.uniform(0.60, BOX_Y - 0.60, 55)
    st_s = star_rng.choice([2.0, 4.0, 7.5], 55, p=[0.6, 0.3, 0.1]) * 4.5
    st_a = star_rng.uniform(0.25, 0.75, 55)
    st_rgba = np.ones((55, 4)); st_rgba[:, 3] = st_a
    stars_d = ax_duct.scatter(st_x0, st_y0, s=st_s, c=st_rgba, edgecolors="none", zorder=0.2, visible=bool(show_stars))
    stars_e = ax_ext.scatter(st_x0, st_y0, s=st_s, c=st_rgba, edgecolors="none", zorder=0.2, visible=bool(show_stars))

    # Background field imshow
    d0, cmap0, vmin0, vmax0 = _select_bg_field(duct_frames[0], bg_field_mode, brightness, True)
    im_duct = ax_duct.imshow(
        d0 if d0 is not None else np.zeros((MHD_NY, MHD_NX)),
        extent=[0.0, BOX_X, 0.0, BOX_Y], origin="lower", cmap=cmap0,
        vmin=vmin0, vmax=vmax0, interpolation="bicubic", alpha=0.92, zorder=1,
        visible=(d0 is not None),
    )
    im_ext = ax_ext.imshow(
        d0 if d0 is not None else np.zeros((MHD_NY, MHD_NX)),
        extent=[0.0, BOX_X, 0.0, BOX_Y], origin="lower", cmap=cmap0,
        vmin=vmin0, vmax=vmax0, interpolation="bicubic", alpha=0.92, zorder=1,
        visible=(d0 is not None),
    )

    # Advected medium particles (ions = red, electrons = blue)
    p_duct_ions = ax_duct.scatter([], [], s=18, c="#ff5555", alpha=0.80, edgecolors="none", zorder=7, visible=bool(show_particles))
    p_duct_elecs = ax_duct.scatter([], [], s=12, c="#38bdf8", alpha=0.75, edgecolors="none", zorder=7, visible=bool(show_particles))
    p_ext_ions = ax_ext.scatter([], [], s=18, c="#ff5555", alpha=0.80, edgecolors="none", zorder=7, visible=bool(show_particles))
    p_ext_elecs = ax_ext.scatter([], [], s=12, c="#38bdf8", alpha=0.75, edgecolors="none", zorder=7, visible=bool(show_particles))

    # Classical duct hardware
    wall_thick = 0.058
    ax_duct.add_patch(Rectangle((HULL_INIT_X - HULL_HALF_LEN, HULL_INIT_Y + HULL_R_MAX), HULL_LENGTH, wall_thick, facecolor="#334155", edgecolor="#e2e8f0", linewidth=1.2, zorder=5))
    ax_duct.add_patch(Rectangle((HULL_INIT_X - HULL_HALF_LEN, HULL_INIT_Y - HULL_R_MAX - wall_thick), HULL_LENGTH, wall_thick, facecolor="#334155", edgecolor="#e2e8f0", linewidth=1.2, zorder=5))
    ax_duct.plot([HULL_INIT_X - HULL_HALF_LEN, HULL_INIT_X - HULL_HALF_LEN], [HULL_INIT_Y + HULL_R_MAX, HULL_INIT_Y + HULL_R_MAX + wall_thick], color=COL_DUCT, linewidth=2.2, zorder=6)
    ax_duct.plot([HULL_INIT_X - HULL_HALF_LEN, HULL_INIT_X - HULL_HALF_LEN], [HULL_INIT_Y - HULL_R_MAX - wall_thick, HULL_INIT_Y - HULL_R_MAX], color=COL_DUCT, linewidth=2.2, zorder=6)

    # Fixed electrode count (charge_strength scales size/glow, NOT node count!)
    n_elec = 12
    ex_pts = np.linspace(HULL_INIT_X - HULL_HALF_LEN + 0.14, HULL_INIT_X + HULL_HALF_LEN - 0.14, n_elec)
    elec_xy = np.vstack([
        np.column_stack([ex_pts, np.full(n_elec, HULL_INIT_Y + HULL_R_MAX - 0.015)]),
        np.column_stack([ex_pts, np.full(n_elec, HULL_INIT_Y - HULL_R_MAX + 0.015)]),
    ])
    duct_elec_sc = ax_duct.scatter(elec_xy[:, 0], elec_xy[:, 1], s=42, c=COL_POS, edgecolors="#ffffff", linewidths=0.45, zorder=8, visible=bool(show_electrodes))

    # External metallic layered capsule (no cutaway!)
    u_ship = np.linspace(-1.0, 1.0, 96)
    s_warp = 0.5 * (np.tanh(1.65 * u_ship) / np.tanh(1.65) + 1.0)
    x_ship_local = -HULL_HALF_LEN + HULL_LENGTH * s_warp
    n_cap_layers = 7 if show_capsule_metal else 1
    cap_patches = []
    for li in range(n_cap_layers):
        t_l = li / max(n_cap_layers - 1, 1)
        c_val = int(235 - 165 * t_l)
        col_hex = f"#{c_val:02x}{min(255, c_val + 8):02x}{min(255, c_val + 18):02x}" if show_capsule_metal else "none"
        p_l = Polygon(
            np.zeros((10, 2)), closed=True, facecolor=col_hex,
            edgecolor="#e2e8f0" if li == 0 else "none",
            linewidth=1.3 if li == 0 else 0.0, alpha=0.98, zorder=5 + li * 0.08,
        )
        ax_ext.add_patch(p_l)
        cap_patches.append(p_l)

    n_ext_nodes = 28
    s_en = np.linspace(0.06, 0.94, n_ext_nodes)
    x_en = -HULL_HALF_LEN + HULL_LENGTH * s_en
    xn_en = 2.0 * s_en - 1.0
    ext_ions_sc = ax_ext.scatter([], [], s=34, c=COL_POS, edgecolors="#ffffff", linewidths=0.3, zorder=8.5, visible=bool(show_electrodes))
    ext_elecs_sc = ax_ext.scatter([], [], s=28, c=COL_NEG, edgecolors="#ffffff", linewidths=0.3, zorder=8.6, visible=bool(show_electrodes))

    # Minimalist live telemetry panel
    ax_tel = fig.add_axes([0.04, 0.032, 0.92, 0.258], facecolor="#050811")
    ax_tel.set_xlim(0.0, 1.0); ax_tel.set_ylim(0.0, 1.0); ax_tel.set_xticks([]); ax_tel.set_yticks([])
    for sp in ax_tel.spines.values():
        sp.set_edgecolor("#1e293b"); sp.set_linewidth(1.2)
    ax_tel.scatter([0.06], [0.915], s=48, c=COL_DUCT, edgecolors="none")
    ax_tel.text(0.088, 0.915, "DUCTED MHD", color=COL_DUCT, fontsize=9.2, fontweight="bold", va="center")
    ax_tel.scatter([0.39], [0.915], s=48, c=COL_EXT, edgecolors="none")
    ax_tel.text(0.418, 0.915, "EXTERNAL PERISTALTIC", color=COL_EXT, fontsize=9.2, fontweight="bold", va="center")
    ax_tel.plot([0.04, 0.96], [0.855, 0.855], color="#1e293b", linewidth=1.0)

    metrics_spec = [
        ("EFFICIENCY  (T / P_in)", 0.72, 0.65, ".3f"),
        ("NET THRUST  (F_tot)",    0.53, max(0.50, 0.50 * float(charge_strength)), "+.3f"),
        ("EXHAUST JUMP  (Δv_ex)",  0.34, max(0.90, 0.80 * float(charge_strength)), "+.2f"),
        ("FIELD IN H  (%)",        0.15, 100.0, ".0f"),
    ]
    bar_x0, bar_w, bar_h = 0.34, 0.45, 0.036
    tel_bars = []
    for label, yc, vmax_b, fmt in metrics_spec:
        ax_tel.text(0.045, yc + 0.025, label, color=COL_TEXT, fontsize=8.4, fontweight="bold", va="center")
        ax_tel.add_patch(Rectangle((bar_x0, yc + 0.034), bar_w, bar_h, facecolor="#111827", edgecolor="none"))
        ax_tel.add_patch(Rectangle((bar_x0, yc - 0.016), bar_w, bar_h, facecolor="#111827", edgecolor="none"))
        b_d = Rectangle((bar_x0, yc + 0.034), 0.01, bar_h, facecolor=COL_DUCT, edgecolor="none")
        b_e = Rectangle((bar_x0, yc - 0.016), 0.01, bar_h, facecolor=COL_EXT, edgecolor="none")
        ax_tel.add_patch(b_d); ax_tel.add_patch(b_e)
        txt_d = ax_tel.text(0.815, yc + 0.052, "", color=COL_DUCT, fontsize=8.8, fontweight="bold", va="center")
        txt_e = ax_tel.text(0.815, yc + 0.002, "", color=COL_EXT, fontsize=8.8, fontweight="bold", va="center")
        tel_bars.append((b_d, b_e, txt_d, txt_e, vmax_b, fmt))

    status_txt = ax_tel.text(0.50, 0.052, "", ha="center", va="center", fontsize=7.8, color=COL_MUTED)

    ax_prog = fig.add_axes([0.04, 0.016, 0.92, 0.004], facecolor="#111827")
    ax_prog.set_xlim(0.0, 1.0); ax_prog.set_ylim(0.0, 1.0); ax_prog.set_axis_off()
    prog_rect = Rectangle((0.0, 0.0), 0.01, 1.0, facecolor=COL_DUCT, edgecolor="none")
    ax_prog.add_patch(prog_rect)

    contour_state = {"duct": [], "ext": []}

    def _clear_contours(key):
        for cs in contour_state[key]:
            try:
                for coll in getattr(cs, "collections", []):
                    coll.remove()
            except Exception:
                pass
            try:
                cs.remove()
            except Exception:
                pass
        contour_state[key].clear()

    def _update_capsule(q1: float, q2: float):
        k_sp = 2.0 * np.pi / max(float(wavelength), 0.25)
        xn_l = 2.0 * s_warp - 1.0
        dr = np.maximum(0.0, 1.0 - xn_l ** 2) * (q1 * np.cos(k_sp * s_warp) + q2 * np.sin(k_sp * s_warp))
        r_prof = np.maximum(0.005, _capsule_radius_profile(xn_l) + dr)
        r_prof[0] = 0.0; r_prof[-1] = 0.0
        for li, patch in enumerate(cap_patches):
            tp = (li / max(n_cap_layers - 1, 1)) ** 1.6 if n_cap_layers > 1 else 0.0
            sy = max(0.04, 1.0 - tp)
            sx = max(0.08, 1.0 - (HULL_R_MAX * tp) / HULL_HALF_LEN)
            xt = HULL_INIT_X + x_ship_local * sx
            poly = np.vstack([
                np.column_stack([xt, HULL_INIT_Y + sy * r_prof]),
                np.column_stack([xt[::-1], HULL_INIT_Y - sy * r_prof]),
            ])
            patch.set_xy(poly)

    q_vis_scale = float(np.clip(charge_strength, 0.35, 2.2))

    def update(idx: int):
        df = duct_frames[idx]
        ef = ext_frames[idx]
        ph = df["phase"]

        if show_stars:
            sx_cur = np.mod(st_x0 + float(v_inflow) * df["t"] * 0.08, BOX_X)
            stars_d.set_offsets(np.column_stack([sx_cur, st_y0]))
            stars_e.set_offsets(np.column_stack([sx_cur, st_y0]))

        # Background field
        dd, cmap_d, vmd0, vmd1 = _select_bg_field(df, bg_field_mode, brightness, True)
        de, cmap_e, vme0, vme1 = _select_bg_field(ef, bg_field_mode, brightness, False)
        if dd is not None:
            if bg_field_mode == "MHD Reconnection (|Jz|)":
                v_hi = max(vmd1, vme1, 0.35)
                im_duct.set_data(dd); im_duct.set_clim(0.0, v_hi)
                im_ext.set_data(de); im_ext.set_clim(0.0, v_hi)
            else:
                im_duct.set_data(dd); im_duct.set_clim(vmd0, vmd1)
                im_ext.set_data(de); im_ext.set_clim(vme0, vme1)
            im_duct.set_cmap(cmap_d); im_ext.set_cmap(cmap_e)
            im_duct.set_visible(True); im_ext.set_visible(True)
        else:
            im_duct.set_visible(False); im_ext.set_visible(False)

        # Real magnetic field contour lines (exact A_z)
        _clear_contours("duct"); _clear_contours("ext")
        if show_b_contours:
            az_d, az_e = df["az"], ef["az"]
            az_min = min(float(np.min(az_d)), float(np.min(az_e)))
            az_max = max(float(np.max(az_d)), float(np.max(az_e)))
            span = max(az_max - az_min, 1e-5)
            levels_az = np.linspace(az_min + 0.03 * span, az_max - 0.03 * span, 18)
            contour_state["duct"].append(ax_duct.contour(xs, ys, az_d, levels=levels_az, colors="#bae6fd", linewidths=0.82, alpha=0.60, zorder=3.5))
            contour_state["ext"].append(ax_ext.contour(xs, ys, az_e, levels=levels_az, colors="#a7f3d0", linewidths=0.82, alpha=0.60, zorder=3.5))

        # Advected medium particles (ions & electrons)
        if show_particles and len(df["px"]) > 0:
            p_duct_ions.set_offsets(np.column_stack([df["px"][0::2], df["py"][0::2]]))
            p_duct_elecs.set_offsets(np.column_stack([df["px"][1::2], df["py"][1::2]]))
            p_ext_ions.set_offsets(np.column_stack([ef["px"][0::2], ef["py"][0::2]]))
            p_ext_elecs.set_offsets(np.column_stack([ef["px"][1::2], ef["py"][1::2]]))

        # Electrodes / surface dipole charges (fixed count, scaled by charge_strength)
        k_sp = 2.0 * np.pi / max(float(wavelength), 0.25)
        if show_electrodes:
            s_el = np.linspace(0.06, 0.94, n_elec)
            w_el = np.sin(ph - k_sp * s_el)
            top_col = np.where(w_el[:, None] >= 0.0, np.array([0.98, 0.44, 0.52]), np.array([0.38, 0.65, 0.98]))
            bot_col = np.where(w_el[:, None] < 0.0, np.array([0.98, 0.44, 0.52]), np.array([0.38, 0.65, 0.98]))
            duct_elec_sc.set_facecolors(np.vstack([top_col, bot_col]))
            sizes_el = (24.0 + 32.0 * np.abs(w_el)) * q_vis_scale
            duct_elec_sc.set_sizes(np.concatenate([sizes_el, sizes_el]))

            dr_en = np.maximum(0.0, 1.0 - xn_en ** 2) * (ef["q1"] * np.cos(k_sp * s_en) + ef["q2"] * np.sin(k_sp * s_en))
            r_en = np.maximum(0.04, _capsule_radius_profile(xn_en) + dr_en)
            w_ion = np.clip(0.5 + 0.5 * np.sin(ph - k_sp * s_en), 0.0, 1.0)
            w_elec = 1.0 - w_ion
            ext_ions_sc.set_offsets(np.vstack([
                np.column_stack([HULL_INIT_X + x_en, HULL_INIT_Y + r_en + 0.015]),
                np.column_stack([HULL_INIT_X + x_en, HULL_INIT_Y - r_en - 0.015]),
            ]))
            ext_elecs_sc.set_offsets(np.vstack([
                np.column_stack([HULL_INIT_X + x_en, HULL_INIT_Y + r_en - 0.012]),
                np.column_stack([HULL_INIT_X + x_en, HULL_INIT_Y - r_en + 0.012]),
            ]))
            ext_ions_sc.set_sizes(np.concatenate([(12 + 30 * w_ion) * q_vis_scale, (12 + 30 * w_ion) * q_vis_scale]))
            ext_elecs_sc.set_sizes(np.concatenate([(10 + 24 * w_elec) * q_vis_scale, (10 + 24 * w_elec) * q_vis_scale]))

        _update_capsule(ef["q1"], ef["q2"])

        vals_d = [df["tp"], df["f_tot"], df["dv_ex"], df["in_duct_pct"]]
        vals_e = [ef["tp"], ef["f_tot"], ef["dv_ex"], ef["in_duct_pct"]]
        for (b_d, b_e, txt_d, txt_e, vmax_b, fmt), vd, ve in zip(tel_bars, vals_d, vals_e):
            b_d.set_width(bar_w * np.clip(vd / vmax_b, 0.01, 1.0))
            b_e.set_width(bar_w * np.clip(ve / vmax_b, 0.01, 1.0))
            suf = "%" if vmax_b == 100.0 else ""
            txt_d.set_text(f"{vd:{fmt}}{suf}")
            txt_e.set_text(f"{ve:{fmt}}{suf}")

        status_txt.set_text(
            f"WALL DRAG: {df['wall_drag']:.3f}   •   "
            f"RESONATOR q: {ef['q_amp']:.4f}   •   "
            f"FLOW v: {float(v_inflow):.2f}   •   t = {df['t']:.2f} s"
        )
        prog_rect.set_width((idx + 1) / n_frames)
        return ()

    ani = FuncAnimation(fig, update, frames=n_frames, interval=1000.0 / fps_val, blit=False)
    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_video.close()
    writer = FFMpegWriter(fps=fps_val, bitrate=2800, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    ani.save(tmp_video.name, writer=writer, dpi=100)
    plt.close(fig)

    df_end = duct_frames[-1]
    ef_end = ext_frames[-1]
    di_L = ENV_PRESETS.get(env_name, ENV_PRESETS[DEFAULT_ENV])["di_over_L"]
    summary_md = (
        f"**{env_name}** | `d_i/L = {di_L:.3g}` | `v_inflow = {float(v_inflow):.2f}` | "
        f"`charge ×{float(charge_strength):.2f}` | `λ = {float(wavelength):.1f} L` | `η = {float(eta):.3f}`\n\n"
        f"| Engine | `T / P_in` | `F_tot` | `Δv_ex` | Field in `H` | Wall Drag / Resonator |\n"
        f"|---|---:|---:|---:|---:|---:|\n"
        f"| **Ducted MHD** | `{df_end['tp']:.3f}` | `{df_end['f_tot']:+.3f}` | `{df_end['dv_ex']:+.2f}` | `{df_end['in_duct_pct']:.0f}%` | drag `{df_end['wall_drag']:.3f}` |\n"
        f"| **External Peristaltic** | **`{ef_end['tp']:.3f}`** | `{ef_end['f_tot']:+.3f}` | `{ef_end['dv_ex']:+.2f}` | `{ef_end['in_duct_pct']:.0f}%` | `q = {ef_end['q_amp']:.4f}` |\n"
    )
    return tmp_video.name, summary_md


# ============================================================
# GRADIO INTERFACE (VERTICAL 9:16 REELS GENERATOR)
# ============================================================

with gr.Blocks(title="VLEO MHD Reels Comparison") as demo:
    gr.Markdown("## VLEO MHD Comparison — Vertical Reels Generator (9:16, Wind Tunnel)")

    with gr.Group():
        gr.Markdown("**1. Environment & Flow (Wind Tunnel)**")
        with gr.Row():
            env_dd = gr.Dropdown(choices=list(ENV_PRESETS.keys()), value=DEFAULT_ENV, label="Plasma environment preset")
            v_inflow_sl = gr.Slider(0.05, 2.5, value=0.65, step=0.05, label="Flow speed (v_inflow)")
            n_particles_sl = gr.Slider(0, 400, value=60, step=10, label="Medium particles (ions + electrons)")
            temp_sl = gr.Slider(0.0, 0.1, value=0.005, step=0.005, label="Medium temperature (jitter)")

    with gr.Group():
        gr.Markdown("**2. Engine Power, Charge & Resonator (fixed electrode/node count)**")
        with gr.Row():
            charge_sl = gr.Slider(0.2, 3.0, value=1.0, step=0.1, label="Engine charge strength (without adding nodes)")
            freq_sl = gr.Slider(0.05, 1.5, value=0.50, step=0.05, label="Wave frequency (Hz)")
            wl_sl = gr.Slider(0.5, 2.0, value=2.0, step=0.1, label="Wavelength (hull lengths)")
            eta_sl = gr.Slider(0.0, 0.08, value=0.025, step=0.005, label="Magnetic resistivity (η)")
        with gr.Row():
            wall_fric_sl = gr.Slider(0.0, 3.0, value=1.2, step=0.1, label="Duct wall friction (0 = ideal)")
            res_chk = gr.Checkbox(value=True, label="Passive 2-mode elastic resonator (external)")
            res_w_sl = gr.Slider(0.2, 2.5, value=0.5, step=0.1, label="Resonator ω0 / ωd")
            res_z_sl = gr.Slider(0.05, 1.0, value=0.25, step=0.05, label="Resonator damping (ζ)")

    with gr.Group():
        gr.Markdown("**3. Visualization Modes (no cutaway)**")
        with gr.Row():
            bg_radio = gr.Radio(
                choices=[
                    "MHD Reconnection (|Jz|)",
                    "Ion Flow (Density & Flux)",
                    "Ion Cocoon (Near-Hull Glow)",
                    "Velocity Field (|v|)",
                    "Pressure (p - p0)",
                    "Off (Black Space)",
                ],
                value="MHD Reconnection (|Jz|)",
                label="Background plasma field",
            )
            bright_sl = gr.Slider(0.2, 2.5, value=1.0, step=0.05, label="Brightness")
        with gr.Row():
            b_chk = gr.Checkbox(value=True, label="Real B-field contours (Az)")
            elec_chk = gr.Checkbox(value=True, label="Electrodes / dipole charges (+/-)")
            metal_chk = gr.Checkbox(value=True, label="Metallic capsule shell")
            part_chk = gr.Checkbox(value=True, label="Medium particles")
            star_chk = gr.Checkbox(value=True, label="Background stars")

    with gr.Group():
        gr.Markdown("**4. Video Time & Resolution**")
        with gr.Row():
            dur_sl = gr.Slider(1.5, 12.0, value=4.5, step=0.5, label="Simulated time (s)")
            frames_sl = gr.Slider(30, 360, value=150, step=15, label="Number of frames")
            fps_sl = gr.Slider(15, 60, value=30, step=5, label="FPS")

    run_btn = gr.Button("Generate Vertical Reels Video (720×1280)", variant="primary")
    video_out = gr.Video(label="9:16 Reels Comparison (.mp4)", autoplay=True)
    summary_out = gr.Markdown(value="")

    run_btn.click(
        generate_reels_video,
        inputs=[
            env_dd, dur_sl, frames_sl, fps_sl, v_inflow_sl, n_particles_sl, temp_sl,
            charge_sl, freq_sl, wl_sl, eta_sl, wall_fric_sl, res_chk, res_w_sl, res_z_sl,
            bg_radio, b_chk, elec_chk, metal_chk, part_chk, star_chk, bright_sl,
        ],
        outputs=[video_out, summary_out],
    )

if __name__ == "__main__":
    demo.launch()