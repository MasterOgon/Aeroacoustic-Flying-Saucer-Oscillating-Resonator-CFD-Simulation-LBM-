import tempfile
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Polygon
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as MplPath
import gradio as gr


# ============================================================
# PART 1: MICROBIO (16:9) CONSTANTS, PBC & PARTICLE/HULL PHYSICS
# ============================================================

FPS = 30
SEED = 7

# 16:9 domain preserving exact physical scales of microbio.py
BOX_X = 6.0
BOX_Y = 3.375  # 6.0 * (9 / 16)
DT = 0.075
SUBSTEPS_PER_FRAME = 8  # 12 * 0.05 = 0.6 physical time units per frame

# Fundamental and calibrated constants
PARTICLE_MASS = 1.0
ELECTRON_MASS = 0.08
COULOMB_K = 0.0036
COULOMB_SOFTENING = 0.25
Q_KIN_EPS = 0.10
Q_KIN_SCALE = 0.00003
DAMPING = 0.015
MEDIUM_TEMP_DEFAULT = 0.005
MEDIUM_TEMP_MAX = 0.1
MEDIUM_THERMAL_COUPLING = 0.05

# Effective Fermi-Dirac statistical repulsion potential for identical fermions
FD_KT_ELEC = 0.018
FD_RF_ELEC = 0.095
FD_LAMBDA_ELEC = 0.025
FD_KT_CORE = 0.045
FD_RF_CORE = 0.190
FD_LAMBDA_CORE = 0.030
FD_CUTOFF_MULT = 8.0

# Hull geometry presets: "Сигара" (default) и "Тик-так" (optional)
HULL_PRESETS = {
    "Сигара": {
        "length": 2.40,
        "r_max": 0.15,
        "cap_start": 0.80,
    },
    "Тик-так": {
        "length": 1.53,
        "r_max": 0.22,
        "cap_start": 0.62,
    },
}

DEFAULT_HULL_SHAPE = "Сигара"

HULL_LENGTH = HULL_PRESETS[DEFAULT_HULL_SHAPE]["length"]
HULL_HALF_LEN = 0.5 * HULL_LENGTH
HULL_R_MAX = HULL_PRESETS[DEFAULT_HULL_SHAPE]["r_max"]
HULL_CAP_START = HULL_PRESETS[DEFAULT_HULL_SHAPE]["cap_start"]


HULL_INIT_X = BOX_X / 2.0
HULL_INIT_Y = BOX_Y / 2.0
HULL_NODES_BASE = 64
HULL_MASS_MULTIPLIER = 1.0
INTERNAL_PARTICLES_BASE = 40
SURFACE_DIPOLE_OFFSET = 0.035
INNER_WALL_CLEARANCE = SURFACE_DIPOLE_OFFSET * 0.5 + 0.045
EXTERIOR_PARTICLE_CLEARANCE = 0.00002
WALL_RESTITUTION = 1.0
FISH_SPATIAL_K = 1.8 * np.pi
DEFAULT_WAVELENGTH_HULL = 2.0 * np.pi / FISH_SPATIAL_K  # ~1.111 hull lengths
#MAX_AMPLITUDE = 0.5
#CURVATURE_GAIN = 12.0

MAX_AMPLITUDE = 0.25
CURVATURE_GAIN = 24.0

# Enlarged cutaway ship geometry (centered in 6.0 x 3.375 domain with margins on left/right)
CUTAWAY_HULL_LENGTH = 4.90
CUTAWAY_HULL_HALF_LEN = 0.5 * CUTAWAY_HULL_LENGTH
CUTAWAY_HULL_R_MAX = 0.65
CUTAWAY_HULL_CAP_START = 0.72

# Calculated amplitude gap between rigid titanium frame and flexible outer shell:
# Max inward wave deflection across all modes is 0.22 * MAX_AMPLITUDE (= 0.055 at MAX_AMPLITUDE=0.25).
# Adding 0.025 actuator/damping safety clearance guarantees zero collision at peak inward stroke.
CUTAWAY_AMPLITUDE_GAP = 0.22 * MAX_AMPLITUDE + 0.025  # 0.080 world units
CUTAWAY_TRUSS_THICKNESS = 0.042
CUTAWAY_N_ACTUATORS = 44

# Trail and LBM / field grid parameters
TRAIL_LEN = 0.0
CFD_NX, CFD_NY = 160, 90   # LBM & plasma field grid (16:9)
PHI_NX, PHI_NY = 120, 68   # Electric potential grid (16:9)
CAPSULE_LAYERS = 14        # Number of nested gradient layers for metallic capsule


# ----------------------------- Periodic Boundaries & Transforms -----------------------------

def minimum_image(d: np.ndarray) -> np.ndarray:
    """Minimum Image Convention (MIC) in a 2D periodic domain [0, BOX_X) x [0, BOX_Y)."""
    d_mic = d.copy()
    d_mic[..., 0] -= BOX_X * np.round(d_mic[..., 0] / BOX_X)
    d_mic[..., 1] -= BOX_Y * np.round(d_mic[..., 1] / BOX_Y)
    return d_mic


def rotate_2d(pts: np.ndarray, angle: float) -> np.ndarray:
    """Rotate 2D points around the origin by `angle` radians."""
    if len(pts) == 0:
        return pts.copy()
    c, s = np.cos(angle), np.sin(angle)
    x = pts[:, 0] * c - pts[:, 1] * s
    y = pts[:, 0] * s + pts[:, 1] * c
    return np.column_stack((x, y))


def _point_in_polygon_mask(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    if len(poly) < 3 or len(points) == 0:
        return np.zeros(len(points), dtype=bool)
    x = points[:, 0]
    y = points[:, 1]
    px = poly[:, 0]
    py = poly[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        cond_y = (py[i] > y) != (py[j] > y)
        slope = (px[j] - px[i]) / ((py[j] - py[i]) + 1e-15)
        x_int = px[i] + (y - py[i]) * slope
        inside ^= cond_y & (x < x_int)
        j = i
    return inside


def _get_unwrapped_hull_poly(hull_pos: np.ndarray, hull_center: np.ndarray) -> np.ndarray:
    """Returns hull polygon in continuous coordinates relative to hull_center."""
    if len(hull_pos) == 0:
        return np.zeros((0, 2), dtype=float)
    rel = minimum_image(np.asarray(hull_pos, dtype=float) - np.asarray(hull_center, dtype=float)[None, :])
    return np.asarray(hull_center, dtype=float)[None, :] + rel


def mask_points_inside_hull_periodic(
    points: np.ndarray,
    hull_unwrapped: np.ndarray,
    hull_center: np.ndarray,
) -> np.ndarray:
    """Checks if points lie inside the polygon under periodic boundary conditions (PBC)."""
    if len(points) == 0 or len(hull_unwrapped) < 3:
        return np.zeros(len(points), dtype=bool)
    pts_in_hull_frame = hull_center[None, :] + minimum_image(points - hull_center[None, :])
    return _point_in_polygon_mask(pts_in_hull_frame, hull_unwrapped)


def enforce_exterior_hull_clearance(
    pos: np.ndarray,
    vel: np.ndarray,
    mass: np.ndarray,
    hull_pos: np.ndarray,
    hull_center: np.ndarray,
    hull_vel: np.ndarray,
    hull_omega: float,
    hull_mass: float,
    hull_inertia: float,
    hull_deform_vel: np.ndarray = None,
    clearance: float = EXTERIOR_PARTICLE_CLEARANCE,
    update_hull_momentum: bool = True,
    disable_pitch_rotation: bool = False,
    lock_lateral_axis: int = None,
):
    """
    Сплошная экранирующая оболочка: выталкивает частицы, пересекшие контур
    или вошедшие в пограничный слой, и передает корпусу полный упругий импульс
    с учетом поступательной, вращательной и деформационной скорости стенки.
    """
    if len(hull_pos) < 3 or len(pos) == 0:
        return hull_vel, (0.0 if disable_pitch_rotation else hull_omega)

    hull_uw = _get_unwrapped_hull_poly(hull_pos, hull_center)
    pts_frame = hull_center[None, :] + minimum_image(pos - hull_center[None, :])

    seg_a = hull_uw
    seg_b = np.roll(hull_uw, -1, axis=0)
    ab = seg_b - seg_a
    ab_len2 = np.sum(ab * ab, axis=1) + 1e-18

    seg_mid = 0.5 * (seg_a + seg_b)
    n_cand = np.column_stack((-ab[:, 1], ab[:, 0]))
    n_unit = n_cand / (np.linalg.norm(n_cand, axis=1, keepdims=True) + 1e-12)
    probe_out = _point_in_polygon_mask(seg_mid + 1e-4 * n_unit, hull_uw)
    outward_n = n_unit * np.where(probe_out[:, None], -1.0, 1.0)

    if hull_deform_vel is not None and len(hull_deform_vel) == len(hull_pos):
        seg_deform_vel = 0.5 * (hull_deform_vel + np.roll(hull_deform_vel, -1, axis=0))
    else:
        seg_deform_vel = np.zeros_like(hull_pos)

    for _ in range(2):
        inside = _point_in_polygon_mask(pts_frame, hull_uw)
        ap = pts_frame[:, None, :] - seg_a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        closest = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        diff = pts_frame[:, None, :] - closest
        dist = np.linalg.norm(diff, axis=2)

        min_seg_idx = np.argmin(dist, axis=1)
        min_dist = dist[np.arange(len(pts_frame)), min_seg_idx]
        nearest_pts = closest[np.arange(len(pts_frame)), min_seg_idx]
        seg_out_n = outward_n[min_seg_idx]

        violated = inside | (min_dist < clearance)
        if not np.any(violated):
            break

        ids = np.where(violated)[0]
        radial_vec = pts_frame[ids] - nearest_pts[ids]
        radial_norm = np.linalg.norm(radial_vec, axis=1, keepdims=True)
        use_radial = (~inside[ids])[:, None] & (radial_norm > 1e-9)
        nn = np.where(use_radial, radial_vec / np.maximum(radial_norm, 1e-12), seg_out_n[ids])

        # Выводим частицу строго на внешнюю поверхность экранирующего слоя
        pts_frame[ids] = nearest_pts[ids] + nn * clearance
        pos[ids] = pts_frame[ids] % np.array([BOX_X, BOX_Y])

        # Полная скорость точки поверхности: движение центра + вращение + изгиб стенки
        r_arm = nearest_pts[ids] - hull_center[None, :]
        eff_omega = 0.0 if disable_pitch_rotation else hull_omega
        v_rot_surf = np.column_stack((-eff_omega * r_arm[:, 1], eff_omega * r_arm[:, 0]))
        v_def_surf = seg_deform_vel[min_seg_idx[ids]]
        v_surf_contact = hull_vel[None, :] + v_rot_surf + v_def_surf

        rel_v = vel[ids] - v_surf_contact
        rel_vn = np.sum(rel_v * nn, axis=1)

        # Любая частица, оказавшаяся внутри (inside), гарантированно пересекла стенку
        collided = (rel_vn < 0.0) | inside[ids]

        if np.any(collided):
            app_ids = ids[collided]
            nn_app = nn[collided]
            r_app = r_arm[collided]
            is_inside_app = inside[app_ids]
            raw_vn = rel_vn[collided]

            # Если частица проскочила глубже середины и уже летит к противоположной стенке,
            # берем модуль нормальной скорости, чтобы корректно отразить её обратно
            vn_app = np.where(is_inside_app & (raw_vn > 0.0), -raw_vn, raw_vn)

            if update_hull_momentum and hull_mass > 1e-12:
                m_p = mass[app_ids]
                r_cross_n = r_app[:, 0] * nn_app[:, 1] - r_app[:, 1] * nn_app[:, 0]
                inv_rot = 0.0 if disable_pitch_rotation else (r_cross_n ** 2) / max(hull_inertia, 1e-6)
                inv_mx = 0.0 if lock_lateral_axis == 0 else (1.0 / hull_mass)
                inv_my = 0.0 if lock_lateral_axis == 1 else (1.0 / hull_mass)
                inv_trans = (nn_app[:, 0] ** 2) * inv_mx + (nn_app[:, 1] ** 2) * inv_my
                inv_eff_mass = (1.0 / m_p) + inv_trans + inv_rot
                j_imp = (1.0 + WALL_RESTITUTION) * (-vn_app) / inv_eff_mass
                imp_vec = j_imp[:, None] * nn_app

                vel[app_ids] += imp_vec / m_p[:, None]
                hull_vel = hull_vel - np.sum(imp_vec, axis=0) / hull_mass
                if lock_lateral_axis is not None:
                    hull_vel[lock_lateral_axis] = 0.0
                if not disable_pitch_rotation:
                    ang_imp = float(np.sum(-j_imp * r_cross_n))
                    hull_omega = float(hull_omega + ang_imp / max(hull_inertia, 1e-6))
                else:
                    hull_omega = 0.0
            else:
                vel[app_ids] -= (1.0 + WALL_RESTITUTION) * vn_app[:, None] * nn_app

    return hull_vel, (0.0 if disable_pitch_rotation else hull_omega)


# ----------------------------- Medium Heat Source & Pairwise Forces -----------------------------

def _medium_target_v_rms(medium_temp: float, mass: np.ndarray) -> np.ndarray:
    t_eff = max(0.0, float(medium_temp))
    return np.sqrt(t_eff / np.maximum(mass, 1e-12))[:, None]


def _apply_medium_heat_source(
    vel: np.ndarray,
    mass: np.ndarray,
    medium_temp: float,
    damping_coeff: float,
    rng: np.random.Generator,
    dt: float,
    flow_drift_vx: float = 0.0,
) -> None:
    """Точный термостат Ланжевена (шаг O в схеме BAOAB), связанный с вязким трением."""
    if len(vel) == 0:
        return
    t_target = max(0.0, float(medium_temp))

    # Общий коэффициент затухания: вязкое трение (gamma_damp = damping / m) + базовая связь
    gamma = MEDIUM_THERMAL_COUPLING + (float(damping_coeff) / np.maximum(mass, 1e-12))
    c = np.exp(-gamma * dt)[:, None]
    sigma = np.sqrt(np.maximum(0.0, 1.0 - c * c))

    # Переходим в систему отсчёта потока
    v_rel = vel.copy()
    v_rel[:, 0] -= flow_drift_vx
    p_before = np.sum(mass[:, None] * v_rel, axis=0)

    if t_target > 0.0:
        v_target = _medium_target_v_rms(t_target, mass)
        thermal_kick = rng.normal(0.0, 1.0, size=v_rel.shape) * v_target
        v_rel = c * v_rel + sigma * thermal_kick
    else:
        # При T = 0 термостат работает как чистое вязкое охлаждение
        v_rel = c * v_rel

    # Сохраняем суммарный импульс среды (чтобы случайный шум не создавал ложный дрейф)
    p_after = np.sum(mass[:, None] * v_rel, axis=0)
    v_rel -= ((p_after - p_before) / np.sum(mass))[None, :]

    # Возвращаемся в лабораторную систему отсчёта
    v_rel[:, 0] += flow_drift_vx
    vel[:] = v_rel


def pairwise_medium_forces(pos: np.ndarray, charge: np.ndarray, species: np.ndarray) -> np.ndarray:
    """Conservative forces between all free medium charges (Coulomb + Q_kin + Fermi-Dirac, MIC)."""
    if len(pos) < 2:
        return np.zeros_like(pos)
    d = minimum_image(pos[:, None, :] - pos[None, :, :])
    r2_raw = np.sum(d * d, axis=2)
    r_raw = np.sqrt(r2_raw + 1e-18)

    r2_soft = r2_raw + COULOMB_SOFTENING ** 2
    np.fill_diagonal(r2_soft, np.inf)
    invr3 = r2_soft ** (-1.5)
    qq = charge[:, None] * charge[None, :]
    f_coul = COULOMB_K * (qq * invr3)[:, :, None] * d

    opp_mask = species[:, None] != species[None, :]
    np.fill_diagonal(opp_mask, False)
    denom_q = (r2_raw + Q_KIN_EPS ** 2) ** 2
    qkin_coeff = (2.0 * Q_KIN_SCALE / denom_q) * opp_mask
    f_qkin = qkin_coeff[:, :, None] * d

    same_core = (species[:, None] == 0) & (species[None, :] == 0)
    same_elec = (species[:, None] == 1) & (species[None, :] == 1)
    same_mask = same_core | same_elec
    np.fill_diagonal(same_mask, False)
    kt = np.where(same_core, FD_KT_CORE, FD_KT_ELEC)
    r_f = np.where(same_core, FD_RF_CORE, FD_RF_ELEC)
    lam = np.where(same_core, FD_LAMBDA_CORE, FD_LAMBDA_ELEC)
    arg = np.clip((r_raw - r_f) / lam, -40.0, 40.0)
    fermi_occ = 1.0 / (1.0 + np.exp(arg))
    mag_fd = (kt / lam) * fermi_occ * same_mask
    mag_fd[r_raw > (r_f + FD_CUTOFF_MULT * lam)] = 0.0
    f_fd = (mag_fd / r_raw)[:, :, None] * d

    return np.sum(f_coul + f_qkin + f_fd, axis=1)


def _compute_hull_wave_coords(
    hull_pos: np.ndarray,
    hull_center: np.ndarray,
    hull_angle: float,
    hull_length: float,
    is_jellyfish: bool = False,
) -> np.ndarray:
    """
    Normalized coordinate in [0, 1] along the propulsion axis:
    - Longitudinal (nose=0 -> tail=1) for Fish, Stingray, and Peristaltic.
    - Vertical (top=0 -> bottom=1) for Jellyfish.
    """
    if len(hull_pos) == 0:
        return np.zeros(0, dtype=float)
    rel = minimum_image(hull_pos - hull_center[None, :])
    loc = rotate_2d(rel, -float(hull_angle))
    if is_jellyfish:
        y_span = max(float(np.max(np.abs(loc[:, 1]))), 1e-6)
        return np.clip(0.5 * (1.0 - loc[:, 1] / y_span), 0.0, 1.0)
    h_len = max(float(hull_length), 1e-6)
    return np.clip((loc[:, 0] + 0.5 * h_len) / h_len, 0.0, 1.0)


def _compute_hull_ion_charge_weights(
    n_nodes: int,
    surface_charge_weight: float,
    wave_coords=None,
    wave_phase: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    mod_depth: float = 1.0,
    pos_phase_shift: float = 0.40,
    nose_pos_suppress: float = 0.75,
    is_jellyfish: bool = False,
):
    """Asymmetric traveling wave modulation for shell (+) and (-) charges."""
    if n_nodes <= 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    if wave_coords is None or len(wave_coords) != n_nodes:
        return (
            np.full(n_nodes, surface_charge_weight, dtype=float),
            np.full(n_nodes, surface_charge_weight, dtype=float),
        )

    coord = np.clip(np.asarray(wave_coords, dtype=float), 0.0, 1.0)
    depth = float(np.clip(mod_depth, 0.0, 1.0))
    shift = float(np.clip(pos_phase_shift, 0.0, 1.0)) * np.pi
    suppress = float(np.clip(nose_pos_suppress, 0.0, 1.0))

    if is_jellyfish:
        # Vertical asymmetric wave synced to Jellyfish bell stroke (1.5*pi phase offset)
        arg = float(wave_phase) + 1.5 * np.pi - 1.5 * np.pi * coord
    else:
        # Longitudinal nose->tail asymmetric wave for Fish, Stingray, Peristaltic
        k = _wavelength_to_k(wavelength)
        arg = float(wave_phase) - k * coord

    # Broad negative trough collects heavy (+) ions; narrow delayed positive peak kicks them off
    w_neg = np.clip(0.5 - 0.5 * np.sin(arg), 0.0, 1.0)
    w_pos = np.clip(0.5 + 0.5 * np.sin(arg - shift), 0.0, 1.0) ** 2.5
    tail_bias = (1.0 - suppress) + suppress * (coord ** 1.2)
    w_pos_raw = w_pos * tail_bias

    w_pos_norm = w_pos_raw * (surface_charge_weight / max(float(np.mean(w_pos_raw)), 1e-9))
    w_neg_norm = w_neg * (surface_charge_weight / max(float(np.mean(w_neg)), 1e-9))

    ion_w = (1.0 - depth) * surface_charge_weight + depth * w_pos_norm
    elec_w = (1.0 - depth) * surface_charge_weight + depth * w_neg_norm
    return ion_w, elec_w


def hull_surface_forces(
    pos: np.ndarray,
    species: np.ndarray,
    charge: np.ndarray,
    hull_ions: np.ndarray,
    hull_elecs: np.ndarray,
    hull_center: np.ndarray,
    surface_charge_weight: float,
    wave_coords=None,
    wave_phase: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    mod_depth: float = 1.0,
    pos_phase_shift: float = 0.40,
    nose_pos_suppress: float = 0.75,
    is_jellyfish: bool = False,
):
    """Conservative interaction between medium charges and hull surface dipoles."""
    n_nodes = len(hull_ions)
    if n_nodes == 0 or len(pos) == 0:
        return np.zeros_like(pos), np.zeros(2), 0.0

    hull_pos_charges = np.vstack([hull_ions, hull_elecs])
    ion_w, elec_w = _compute_hull_ion_charge_weights(
        n_nodes,
        surface_charge_weight,
        wave_coords=wave_coords,
        wave_phase=wave_phase,
        wavelength=wavelength,
        mod_depth=mod_depth,
        pos_phase_shift=pos_phase_shift,
        nose_pos_suppress=nose_pos_suppress,
        is_jellyfish=is_jellyfish,
    )
    hull_q = np.concatenate([ion_w, -elec_w])

    dr = minimum_image(pos[:, None, :] - hull_pos_charges[None, :, :])
    r2_raw = np.sum(dr * dr, axis=2)
    r2_soft = r2_raw + COULOMB_SOFTENING ** 2
    qq = charge[:, None] * hull_q[None, :]
    pair_f_coul = COULOMB_K * ((qq * (r2_soft ** (-1.5)))[:, :, None] * dr)

    pair_f_qkin = np.zeros_like(dr)
    pair_f_fd = np.zeros_like(dr)

    core_mask = species == 0
    elec_mask = species == 1

    if np.any(core_mask):
        p_core = pos[core_mask]
        dr_cc = minimum_image(p_core[:, None, :] - hull_ions[None, :, :])
        r_cc = np.linalg.norm(dr_cc, axis=2) + 1e-12
        arg_cc = np.clip((r_cc - FD_RF_CORE) / FD_LAMBDA_CORE, -40.0, 40.0)
        mag_cc = (FD_KT_CORE / FD_LAMBDA_CORE) * ion_w[None, :] / (1.0 + np.exp(arg_cc))
        mag_cc[r_cc > (FD_RF_CORE + FD_CUTOFF_MULT * FD_LAMBDA_CORE)] = 0.0
        pair_f_fd[core_mask, :n_nodes, :] += (mag_cc / r_cc)[:, :, None] * dr_cc

        dr_ce = minimum_image(p_core[:, None, :] - hull_elecs[None, :, :])
        r2_ce = np.sum(dr_ce * dr_ce, axis=2)
        coeff_ce = (2.0 * Q_KIN_SCALE * elec_w[None, :]) / ((r2_ce + Q_KIN_EPS ** 2) ** 2)
        pair_f_qkin[core_mask, n_nodes:, :] += coeff_ce[:, :, None] * dr_ce

    if np.any(elec_mask):
        p_elec = pos[elec_mask]
        dr_ee = minimum_image(p_elec[:, None, :] - hull_elecs[None, :, :])
        r_ee = np.linalg.norm(dr_ee, axis=2) + 1e-12
        arg_ee = np.clip((r_ee - FD_RF_ELEC) / FD_LAMBDA_ELEC, -40.0, 40.0)
        mag_ee = (FD_KT_ELEC / FD_LAMBDA_ELEC) * elec_w[None, :] / (1.0 + np.exp(arg_ee))
        mag_ee[r_ee > (FD_RF_ELEC + FD_CUTOFF_MULT * FD_LAMBDA_ELEC)] = 0.0
        pair_f_fd[elec_mask, n_nodes:, :] += (mag_ee / r_ee)[:, :, None] * dr_ee

        dr_ec = minimum_image(p_elec[:, None, :] - hull_ions[None, :, :])
        r2_ec = np.sum(dr_ec * dr_ec, axis=2)
        coeff_ec = (2.0 * Q_KIN_SCALE * ion_w[None, :]) / ((r2_ec + Q_KIN_EPS ** 2) ** 2)
        pair_f_qkin[elec_mask, :n_nodes, :] += coeff_ec[:, :, None] * dr_ec

    pair_total_on_med = pair_f_coul + pair_f_qkin + pair_f_fd
    total_force_on_medium = np.sum(pair_total_on_med, axis=1)

    force_on_hull_nodes = -np.sum(pair_total_on_med, axis=0)
    reaction_on_hull = np.sum(force_on_hull_nodes, axis=0)

    r_arm = minimum_image(hull_pos_charges - hull_center[None, :])
    torque_on_hull = float(
        np.sum(r_arm[:, 0] * force_on_hull_nodes[:, 1] - r_arm[:, 1] * force_on_hull_nodes[:, 0])
    )
    return total_force_on_medium, reaction_on_hull, torque_on_hull


# ----------------------------- Passive 2-Mode Elastic Resonator -----------------------------

def _evaluate_modal_hull_deformation(
    x_norm: np.ndarray,
    q1: float,
    q2: float,
    mode_fish: float,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    stingray_mode: bool = False,
    peristaltic_mode: bool = False,
):
    """Evaluates local hull bending/breathing from 2 passive modal coordinates (q1, q2)."""
    s = 0.5 * (x_norm + 1.0)
    spatial_k = _wavelength_to_k(wavelength)
    c_ks = np.cos(spatial_k * s)
    s_ks = np.sin(spatial_k * s)
    q_comb = q1 * c_ks + q2 * s_ks
    zeros = np.zeros_like(s)

    if peristaltic_mode:
        env = np.maximum(0.0, 1.0 - x_norm ** 2)
        dr = env * q_comb
        return zeros, dr
    if mode_fish < 0.5:
        # Jellyfish symmetric bell oscillation driven by passive mode q1/q2
        env = np.maximum(0.0, 1.0 - x_norm ** 2)
        yc = env * q_comb
        return yc, zeros
    if stingray_mode:
        n_waves = max(spatial_k / (2.0 * np.pi), 1.0)
        env = np.ones_like(s) / np.sqrt(n_waves)
        yc = env * q_comb
        return yc, zeros
    # Fish: nose-to-tail bending envelope
    env = np.maximum(0.0, s) ** 1.35
    yc = env * q_comb
    return yc, zeros


def make_hull_nodes_modal(
    mode,
    q1: float,
    q2: float,
    n_nodes: int,
    center_xy=None,
    hull_angle: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    geom: dict = None,
):
    """Builds hull contour, dipole charges, and modal basis metadata from passive (q1, q2)."""
    g = geom if geom is not None else get_hull_geom(False)
    if center_xy is None:
        center_xy = np.array([HULL_INIT_X, HULL_INIT_Y], dtype=float)
    else:
        center_xy = np.asarray(center_xy, dtype=float)

    n_nodes = max(0, int(n_nodes))
    if n_nodes == 0:
        empty = np.zeros((0, 2))
        return empty, empty, empty, empty, None, 1.0

    mode_fish = _mode_blend(mode)
    stingray_mode = _is_stingray_mode(mode)
    peristaltic_mode = _is_peristaltic_mode(mode)

    u_fine = np.linspace(0.0, 1.0, 320, endpoint=False)
    theta = 2.0 * np.pi * u_fine
    s = 0.5 - 0.5 * np.cos(theta)
    x_norm = 2.0 * s - 1.0
    r_prof = _bacterium_radius_profile(x_norm, r_max=g["r_max"], cap_start=g["cap_start"])
    side_sign = np.where(np.sin(theta) >= 0.0, 1.0, -1.0)
    yc, dr = _evaluate_modal_hull_deformation(
        x_norm, q1, q2, mode_fish, wavelength=wavelength,
        stingray_mode=stingray_mode, peristaltic_mode=peristaltic_mode,
    )
    x_f = x_norm * g["half_len"]
    y_f = yc + side_sign * np.maximum(0.02, r_prof + dr)

    seg_dx = np.roll(x_f, -1) - x_f
    seg_dy = np.roll(y_f, -1) - y_f
    curr_len = float(np.sum(np.hypot(seg_dx, seg_dy)))
    length_scale = g["ref_perimeter"] / max(curr_len, 1e-9)

    cx_f = float(np.mean(x_f))
    cy_f = float(np.mean(y_f))
    x_s = (x_f - cx_f) * length_scale
    y_s = (y_f - cy_f) * length_scale

    d_s = np.hypot(np.roll(x_s, -1) - x_s, np.roll(y_s, -1) - y_s)
    cum_s = np.concatenate([[0.0], np.cumsum(d_s)])
    total_s = cum_s[-1]
    target_s = np.linspace(0.0, total_s, n_nodes, endpoint=False)

    x = np.interp(target_s, cum_s, np.append(x_s, x_s[0]))
    y = np.interp(target_s, cum_s, np.append(y_s, y_s[0]))

    tx = np.roll(x, -1) - np.roll(x, 1)
    ty = np.roll(y, -1) - np.roll(y, 1)
    t_norm = np.hypot(tx, ty) + 1e-12
    tx /= t_norm
    ty /= t_norm

    n1_x, n1_y = ty, -tx
    n2_x, n2_y = -ty, tx
    dot1 = float(np.sum((x - np.mean(x)) * n1_x + (y - np.mean(y)) * n1_y))
    normals_local = np.column_stack((n1_x, n1_y)) if dot1 >= 0.0 else np.column_stack((n2_x, n2_y))

    local_hull = np.column_stack((x, y))
    rot_hull = rotate_2d(local_hull, hull_angle)
    normals = rotate_2d(normals_local, hull_angle)

    hull_pos = center_xy[None, :] + rot_hull
    hull_ions = hull_pos - normals * (SURFACE_DIPOLE_OFFSET * 0.5)
    hull_elecs = hull_pos + normals * (SURFACE_DIPOLE_OFFSET * 0.5)
    return hull_pos, hull_ions, hull_elecs, normals, None, length_scale


def compute_hull_node_forces(
    pos: np.ndarray,
    species: np.ndarray,
    charge: np.ndarray,
    hull_ions: np.ndarray,
    hull_elecs: np.ndarray,
    surface_charge_weight: float,
    wave_coords=None,
    wave_phase: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    mod_depth: float = 1.0,
    pos_phase_shift: float = 0.40,
    nose_pos_suppress: float = 0.75,
    is_jellyfish: bool = False,
):
    """Returns (force_on_each_hull_node (n_nodes, 2), total_reaction_on_hull (2,))."""
    n_nodes = len(hull_ions)
    if n_nodes == 0 or len(pos) == 0:
        return np.zeros((n_nodes, 2), dtype=float), np.zeros(2, dtype=float)

    hull_pos_charges = np.vstack([hull_ions, hull_elecs])
    ion_w, elec_w = _compute_hull_ion_charge_weights(
        n_nodes, surface_charge_weight, wave_coords=wave_coords, wave_phase=wave_phase,
        wavelength=wavelength, mod_depth=mod_depth,
        pos_phase_shift=pos_phase_shift, nose_pos_suppress=nose_pos_suppress,
        is_jellyfish=is_jellyfish,
    )
    hull_q = np.concatenate([ion_w, -elec_w])

    dr = minimum_image(pos[:, None, :] - hull_pos_charges[None, :, :])
    r2_raw = np.sum(dr * dr, axis=2)
    r2_soft = r2_raw + COULOMB_SOFTENING ** 2
    qq = charge[:, None] * hull_q[None, :]
    pair_f_coul = COULOMB_K * ((qq * (r2_soft ** (-1.5)))[:, :, None] * dr)

    pair_f_qkin = np.zeros_like(dr)
    pair_f_fd = np.zeros_like(dr)
    core_mask = species == 0
    elec_mask = species == 1

    if np.any(core_mask):
        p_core = pos[core_mask]
        dr_cc = minimum_image(p_core[:, None, :] - hull_ions[None, :, :])
        r_cc = np.linalg.norm(dr_cc, axis=2) + 1e-12
        arg_cc = np.clip((r_cc - FD_RF_CORE) / FD_LAMBDA_CORE, -40.0, 40.0)
        mag_cc = (FD_KT_CORE / FD_LAMBDA_CORE) * ion_w[None, :] / (1.0 + np.exp(arg_cc))
        mag_cc[r_cc > (FD_RF_CORE + FD_CUTOFF_MULT * FD_LAMBDA_CORE)] = 0.0
        pair_f_fd[core_mask, :n_nodes, :] += (mag_cc / r_cc)[:, :, None] * dr_cc

        dr_ce = minimum_image(p_core[:, None, :] - hull_elecs[None, :, :])
        r2_ce = np.sum(dr_ce * dr_ce, axis=2)
        coeff_ce = (2.0 * Q_KIN_SCALE * elec_w[None, :]) / ((r2_ce + Q_KIN_EPS ** 2) ** 2)
        pair_f_qkin[core_mask, n_nodes:, :] += coeff_ce[:, :, None] * dr_ce

    if np.any(elec_mask):
        p_elec = pos[elec_mask]
        dr_ee = minimum_image(p_elec[:, None, :] - hull_elecs[None, :, :])
        r_ee = np.linalg.norm(dr_ee, axis=2) + 1e-12
        arg_ee = np.clip((r_ee - FD_RF_ELEC) / FD_LAMBDA_ELEC, -40.0, 40.0)
        mag_ee = (FD_KT_ELEC / FD_LAMBDA_ELEC) * elec_w[None, :] / (1.0 + np.exp(arg_ee))
        mag_ee[r_ee > (FD_RF_ELEC + FD_CUTOFF_MULT * FD_LAMBDA_ELEC)] = 0.0
        pair_f_fd[elec_mask, n_nodes:, :] += (mag_ee / r_ee)[:, :, None] * dr_ee

        dr_ec = minimum_image(p_elec[:, None, :] - hull_ions[None, :, :])
        r2_ec = np.sum(dr_ec * dr_ec, axis=2)
        coeff_ec = (2.0 * Q_KIN_SCALE * ion_w[None, :]) / ((r2_ec + Q_KIN_EPS ** 2) ** 2)
        pair_f_qkin[elec_mask, :n_nodes, :] += coeff_ec[:, :, None] * dr_ec

    f_on_charges = -np.sum(pair_f_coul + pair_f_qkin + pair_f_fd, axis=0)
    f_on_nodes = f_on_charges[:n_nodes] + f_on_charges[n_nodes:]
    return f_on_nodes, np.sum(f_on_nodes, axis=0)


# ----------------------------- Hull Geometry & Kinematics -----------------------------

def _bacterium_radius_profile(
    x_norm: np.ndarray,
    r_max: float = HULL_R_MAX,
    cap_start: float = HULL_CAP_START,
) -> np.ndarray:
    abs_x = np.abs(x_norm)
    cap_t = np.clip((abs_x - cap_start) / max(1.0 - cap_start, 1e-6), 0.0, 1.0)
    return np.where(
        abs_x < cap_start,
        r_max,
        r_max * np.sqrt(np.maximum(0.0, 1.0 - cap_t ** 2)),
    )


def _reference_perimeter_length(
    n_samples: int = 400,
    half_len: float = HULL_HALF_LEN,
    r_max: float = HULL_R_MAX,
    cap_start: float = HULL_CAP_START,
) -> float:
    u = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    theta = 2.0 * np.pi * u
    s = 0.5 - 0.5 * np.cos(theta)
    x_norm = 2.0 * s - 1.0
    r_prof = _bacterium_radius_profile(x_norm, r_max=r_max, cap_start=cap_start)
    sign_y = np.where(np.sin(theta) >= 0.0, 1.0, -1.0)
    x = HULL_INIT_X + x_norm * half_len
    y = HULL_INIT_Y + sign_y * r_prof
    dx = np.roll(x, -1) - x
    dy = np.roll(y, -1) - y
    return float(np.sum(np.hypot(dx, dy)))


REF_PERIMETER = _reference_perimeter_length()
CUTAWAY_REF_PERIMETER = _reference_perimeter_length(
    400, CUTAWAY_HULL_HALF_LEN, CUTAWAY_HULL_R_MAX, CUTAWAY_HULL_CAP_START
)

_PRESET_GEOMS = {}
for _name, _cfg in HULL_PRESETS.items():
    _hl = 0.5 * _cfg["length"]
    _rm = _cfg["r_max"]
    _cs = _cfg["cap_start"]
    _PRESET_GEOMS[_name] = {
        "shape_name": _name,
        "length": _cfg["length"],
        "half_len": _hl,
        "r_max": _rm,
        "cap_start": _cs,
        "ref_perimeter": _reference_perimeter_length(400, _hl, _rm, _cs),
    }


def get_hull_geom(cutaway: bool = False, hull_shape: str = DEFAULT_HULL_SHAPE) -> dict:
    if cutaway:
        return {
            "shape_name": "Cutaway",
            "length": CUTAWAY_HULL_LENGTH,
            "half_len": CUTAWAY_HULL_HALF_LEN,
            "r_max": CUTAWAY_HULL_R_MAX,
            "cap_start": CUTAWAY_HULL_CAP_START,
            "ref_perimeter": CUTAWAY_REF_PERIMETER,
        }
    key = hull_shape if hull_shape in _PRESET_GEOMS else DEFAULT_HULL_SHAPE
    return dict(_PRESET_GEOMS[key])


def _mode_blend(mode) -> float:
    if isinstance(mode, (int, float, np.floating)):
        return float(np.clip(mode, 0.0, 1.0))
    if isinstance(mode, str) and ("jellyfish" in mode.lower() or "медуза" in mode.lower()):
        return 0.0
    return 1.0


def _is_stingray_mode(mode) -> bool:
    return isinstance(mode, str) and ("stingray" in mode.lower() or "скат" in mode.lower())


def _is_peristaltic_mode(mode) -> bool:
    return isinstance(mode, str) and ("peristaltic" in mode.lower() or "worm" in mode.lower() or "черв" in mode.lower())


def _wavelength_to_k(wavelength: float) -> float:
    wl = max(float(wavelength), 0.1)
    return 2.0 * np.pi / wl

def _evaluate_bacterium_deformation(
    x_norm: np.ndarray,
    phase: float,
    amplitude: float,
    mode_fish: float,
    sharpness: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    stingray_mode: bool = False,
    peristaltic_mode: bool = False,
    hull_length: float = HULL_LENGTH,
):
    hull_half_len = 0.5 * hull_length
    sh = float(np.clip(sharpness, 0.0, 1.0))

    # 1. Медуза: быстрый полутакт — когда середина прогибается вверх (sin(phase) растёт около phase = 0, 2*pi...).
    # Увеличиваем этот пик скорости до ~2.3x, а возврат замедляем, сохраняя монотонность (производная > 0).
    jelly_asym = (0.45 + 0.50 * sh) * np.sin(phase) + (0.18 * sh) * np.sin(2.0 * phase)
    asym_phase_jelly = phase + jelly_asym
        # 2. Рыба: сжатие каждого полупериода (pi) в быстрый импульс волны + пауза между полутактами.
    # Коэффициенты подобраны так, чтобы производная была строго >= 0 (без обратного хода волны),
    # но в момент импульса волна пробегала по всему телу в ~4.5 раза быстрее базовой частоты.
    phase_shifted = phase - 0.30 * np.pi
    fish_asym = sh * (0.48 * np.sin(2.0 * phase_shifted) + 0.08 * np.sin(4.0 * phase_shifted))
    asym_phase_fish = phase + fish_asym

    
        

    
    asym_phase = mode_fish * asym_phase_fish + (1.0 - mode_fish) * asym_phase_jelly

    s = 0.5 * (x_norm + 1.0)
    ds_dx = 1.0 / max(hull_length, 1e-9)

    amp_clamped = float(np.clip(amplitude, 0.0, MAX_AMPLITUDE))
    spatial_k = _wavelength_to_k(wavelength)

    center_bow = np.maximum(0.0, 1.0 - x_norm ** 2)
    if peristaltic_mode:
        wave_arg = asym_phase_fish - spatial_k * s
        rad_amp = amp_clamped * 0.09
        dg_dx = -2.0 * x_norm / max(hull_half_len, 1e-9)
        d2g_dx2 = -2.0 / max(hull_half_len ** 2, 1e-9)
        sw = np.sin(wave_arg)
        cw = np.cos(wave_arg)
        dk_dx = -spatial_k * ds_dx
        dr = rad_amp * center_bow * sw
        d2dr_dx2 = rad_amp * (
            d2g_dx2 * sw
            + 2.0 * dg_dx * dk_dx * cw
            - center_bow * (dk_dx ** 2) * sw
        )
        zeros = np.zeros_like(s)
        return zeros, zeros, dr, d2dr_dx2, asym_phase_fish, wave_arg

    bow_amp = amp_clamped * 0.22
    bow_offset = bow_amp * np.sin(asym_phase) * center_bow * (1.0 - mode_fish)

    if stingray_mode:
        # Режим «Скат»: равномерная амплитуда по всей длине; при коротких волнах
        # мягко ограничиваем наклон, чтобы корпус не сжимался по периметру
        n_waves = max(spatial_k / (2.0 * np.pi), 1.0)
        envelope_wave = np.ones_like(s)
        denv_dx = np.zeros_like(s)
        wave_amp = amp_clamped * 0.14 / np.sqrt(n_waves)
    else:
        # Классическая плавная волна рыбы без искажения формы
        envelope_wave = np.maximum(0.0, s) ** 1.35
        denv_dx = 1.35 * (np.maximum(s, 1e-9) ** 0.35) * ds_dx
        wave_amp = amp_clamped * 0.16

    wave_arg = asym_phase - spatial_k * s
    wave_offset = wave_amp * envelope_wave * np.sin(wave_arg) * mode_fish

    y_local_center = bow_offset + wave_offset

    d2y_dx2_bow = bow_amp * np.sin(asym_phase) * (-4.0 * ds_dx ** 2) * (1.0 - mode_fish)
    d2y_dx2_wave = (
        wave_amp
        * (
            -2.0 * denv_dx * spatial_k * ds_dx * np.cos(wave_arg)
            - envelope_wave * (spatial_k * ds_dx) ** 2 * np.sin(wave_arg)
        )
        * mode_fish
    )
    d2y_dx2 = d2y_dx2_bow + d2y_dx2_wave
    zeros = np.zeros_like(s)
    return y_local_center, d2y_dx2, zeros, zeros, asym_phase, wave_arg


    
def _evaluate_bacterium_contour(
    u: np.ndarray,
    phase: float,
    amplitude: float,
    mode_fish: float,
    sharpness: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    stingray_mode: bool = False,
    peristaltic_mode: bool = False,
    geom: dict = None,
):
    g = geom if geom is not None else get_hull_geom(False)
    theta = 2.0 * np.pi * u
    s = 0.5 - 0.5 * np.cos(theta)
    x_norm = 2.0 * s - 1.0

    y_local_center, d2y_dx2, dr, d2dr_dx2, _, _ = _evaluate_bacterium_deformation(
        x_norm,
        phase,
        amplitude,
        mode_fish,
        sharpness=sharpness,
        wavelength=wavelength,
        stingray_mode=stingray_mode,
        peristaltic_mode=peristaltic_mode,
        hull_length=g["length"],
    )

    r_prof = _bacterium_radius_profile(x_norm, r_max=g["r_max"], cap_start=g["cap_start"])
    side_sign = np.where(np.sin(theta) >= 0.0, 1.0, -1.0)
    x_raw = x_norm * g["half_len"]
    y_raw = y_local_center + side_sign * np.maximum(0.0, r_prof + dr)

    spatial_k = _wavelength_to_k(wavelength)
    k_norm = min(1.0, FISH_SPATIAL_K / max(spatial_k, 1e-6)) if (stingray_mode or peristaltic_mode) else 1.0
    curvature_center = -d2y_dx2 * k_norm
    curvature_rad = -d2dr_dx2 * k_norm

    q_running = -np.tanh((side_sign * curvature_center + 2.0 * curvature_rad) * CURVATURE_GAIN)
    return x_raw, y_raw, q_running




def generate_internal_particles_local(n_internal: int, geom: dict = None) -> np.ndarray:
    g = geom if geom is not None else get_hull_geom(False)
    n_internal = max(0, int(n_internal))
    if n_internal == 0:
        return np.zeros((0, 2), dtype=float)

    aspect = g["length"] / max(2.0 * g["r_max"], 1e-6)
    nx = max(4, int(np.ceil(np.sqrt(n_internal * aspect * 1.35))))
    ny = max(2, int(np.ceil(np.sqrt(n_internal / max(aspect, 0.2) * 1.35))))

    xs = np.linspace(-0.92, 0.92, nx)
    ys = np.linspace(-0.82, 0.82, ny)
    gx, gy = np.meshgrid(xs, ys)
    cand_x = gx.ravel()
    cand_y = gy.ravel() * g["r_max"]

    r_lim = _bacterium_radius_profile(cand_x, r_max=g["r_max"] * 0.84, cap_start=g["cap_start"])
    valid = np.abs(cand_y) <= r_lim
    vx = cand_x[valid]
    vy = cand_y[valid]

    r_local_full = np.maximum(_bacterium_radius_profile(vx, r_max=g["r_max"], cap_start=g["cap_start"]), 1e-6)
    y_frac = vy / r_local_full

    if len(vx) >= n_internal:
        idx = np.linspace(0, len(vx) - 1, n_internal, dtype=int)
        return np.column_stack((vx[idx], y_frac[idx]))

    scale = int(np.ceil(np.sqrt(n_internal / max(len(vx), 1)))) + 1
    xs = np.linspace(-0.94, 0.94, nx * scale)
    ys = np.linspace(-0.86, 0.86, ny * scale)
    gx, gy = np.meshgrid(xs, ys)
    cand_x = gx.ravel()
    cand_y = gy.ravel() * g["r_max"]
    r_lim = _bacterium_radius_profile(cand_x, r_max=g["r_max"] * 0.86, cap_start=g["cap_start"])
    valid = np.abs(cand_y) <= r_lim
    vx = cand_x[valid]
    vy = cand_y[valid]
    r_local_full = np.maximum(_bacterium_radius_profile(vx, r_max=g["r_max"], cap_start=g["cap_start"]), 1e-6)
    y_frac = vy / r_local_full
    idx = np.linspace(0, len(vx) - 1, min(n_internal, len(vx)), dtype=int)
    return np.column_stack((vx[idx], y_frac[idx]))


def _constrain_points_inside_hull(
    pts_local: np.ndarray,
    hull_local: np.ndarray,
    clearance: float = INNER_WALL_CLEARANCE,
) -> np.ndarray:
    """Keeps internal particles strictly inside the closed hull contour."""
    if len(pts_local) == 0 or len(hull_local) < 3:
        return pts_local

    constrained = pts_local.copy()
    seg_a = hull_local
    seg_b = np.roll(hull_local, -1, axis=0)
    ab = seg_b - seg_a
    ab_len2 = np.sum(ab * ab, axis=1) + 1e-18

    seg_mid = 0.5 * (seg_a + seg_b)
    n_cand = np.column_stack((-ab[:, 1], ab[:, 0]))
    n_norm = np.linalg.norm(n_cand, axis=1, keepdims=True) + 1e-12
    n_unit = n_cand / n_norm
    probe_in = _point_in_polygon_mask(seg_mid + 1e-4 * n_unit, hull_local)
    inward_sign = np.where(probe_in[:, None], 1.0, -1.0)
    inward_n = n_unit * inward_sign

    for _ in range(3):
        inside = _point_in_polygon_mask(constrained, hull_local)
        ap = constrained[:, None, :] - seg_a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        closest = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        diff = constrained[:, None, :] - closest
        dist = np.linalg.norm(diff, axis=2)

        min_seg_idx = np.argmin(dist, axis=1)
        min_dist = dist[np.arange(len(constrained)), min_seg_idx]
        nearest_pt = closest[np.arange(len(constrained)), min_seg_idx]
        seg_in_n = inward_n[min_seg_idx]

        violated = (~inside) | (min_dist < clearance)
        if not np.any(violated):
            break

        constrained[violated] = nearest_pt[violated] + seg_in_n[violated] * clearance

    return constrained


def evaluate_internal_particles_world(
    internal_norm: np.ndarray,
    mode,
    phase: float,
    amplitude: float,
    center_xy: np.ndarray,
    hull_angle: float,
    length_scale: float = 1.0,
    sharpness: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    geom: dict = None,
) -> np.ndarray:
    g = geom if geom is not None else get_hull_geom(False)
    if len(internal_norm) == 0:
        return np.zeros((0, 2), dtype=float)
    mode_fish = _mode_blend(mode)
    stingray_mode = _is_stingray_mode(mode)
    peristaltic_mode = _is_peristaltic_mode(mode)

    u_fine = np.linspace(0.0, 1.0, 400, endpoint=False)
    x_f, y_f, _ = _evaluate_bacterium_contour(
        u_fine, phase, float(amplitude), mode_fish, sharpness=sharpness,
        wavelength=wavelength, stingray_mode=stingray_mode,
        peristaltic_mode=peristaltic_mode, geom=g,
    )
    cx_f = float(np.mean(x_f))
    cy_f = float(np.mean(y_f))
    hull_local = np.column_stack(((x_f - cx_f) * length_scale, (y_f - cy_f) * length_scale))

    x_norm = internal_norm[:, 0]
    y_frac = internal_norm[:, 1]
    y_center_off, _, dr_off, _, _, _ = _evaluate_bacterium_deformation(
        x_norm, phase, float(amplitude), mode_fish, sharpness=sharpness,
        wavelength=wavelength, stingray_mode=stingray_mode,
        peristaltic_mode=peristaltic_mode, hull_length=g["length"],
    )

    eps_x = 1e-3
    x_plus = np.clip(x_norm + eps_x, -1.0, 1.0)
    x_minus = np.clip(x_norm - eps_x, -1.0, 1.0)
    y_plus, _, _, _, _, _ = _evaluate_bacterium_deformation(
        x_plus, phase, float(amplitude), mode_fish, sharpness=sharpness,
        wavelength=wavelength, stingray_mode=stingray_mode,
        peristaltic_mode=peristaltic_mode, hull_length=g["length"],
    )
    y_minus, _, _, _, _, _ = _evaluate_bacterium_deformation(
        x_minus, phase, float(amplitude), mode_fish, sharpness=sharpness,
        wavelength=wavelength, stingray_mode=stingray_mode,
        peristaltic_mode=peristaltic_mode, hull_length=g["length"],
    )
    dx_c = (x_plus - x_minus) * g["half_len"]
    dy_c = y_plus - y_minus
    seg_l = np.hypot(dx_c, dy_c) + 1e-12
    nx_c = -dy_c / seg_l
    ny_c = dx_c / seg_l

    r_prof = np.maximum(0.01, (_bacterium_radius_profile(x_norm, r_max=g["r_max"], cap_start=g["cap_start"]) + dr_off) * 0.78)
    radial_offset = y_frac * r_prof
    x_raw = x_norm * g["half_len"] + nx_c * radial_offset
    y_raw = y_center_off + ny_c * radial_offset

    x_local = (x_raw - cx_f) * length_scale
    y_local = (y_raw - cy_f) * length_scale
    local_pts = np.column_stack((x_local, y_local))
    local_pts = _constrain_points_inside_hull(local_pts, hull_local, clearance=INNER_WALL_CLEARANCE)

    rot_pts = rotate_2d(local_pts, hull_angle)
    return rot_pts + center_xy[None, :]


def make_hull_nodes(
    mode,
    phase: float,
    amplitude: float,
    n_nodes: int,
    running_charges: bool = False,
    center_xy=None,
    hull_angle: float = 0.0,
    sharpness: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    geom: dict = None,
    pvdf_state: dict = None,
    dt_step: float = DT,
):
    g = geom if geom is not None else get_hull_geom(False)
    if center_xy is None:
        center_xy = np.array([HULL_INIT_X, HULL_INIT_Y], dtype=float)
    else:
        center_xy = np.asarray(center_xy, dtype=float)

    n_nodes = max(0, int(n_nodes))
    if n_nodes == 0:
        empty = np.zeros((0, 2))
        return empty, empty, empty, empty, None, 1.0

    mode_fish = _mode_blend(mode)
    stingray_mode = _is_stingray_mode(mode)
    peristaltic_mode = _is_peristaltic_mode(mode)
    u_fine = np.linspace(0.0, 1.0, 400, endpoint=False)
    x_f, y_f, q_f_eq = _evaluate_bacterium_contour(
        u_fine, phase, float(amplitude), mode_fish, sharpness=sharpness,
        wavelength=wavelength, stingray_mode=stingray_mode,
        peristaltic_mode=peristaltic_mode, geom=g,
    )
    q_f = q_f_eq

    seg_dx = np.roll(x_f, -1) - x_f
    seg_dy = np.roll(y_f, -1) - y_f
    curr_len = float(np.sum(np.hypot(seg_dx, seg_dy)))
    length_scale = g["ref_perimeter"] / max(curr_len, 1e-9)

    cx_f = float(np.mean(x_f))
    cy_f = float(np.mean(y_f))
    x_s = (x_f - cx_f) * length_scale
    y_s = (y_f - cy_f) * length_scale

    d_s = np.hypot(np.roll(x_s, -1) - x_s, np.roll(y_s, -1) - y_s)
    cum_s = np.concatenate([[0.0], np.cumsum(d_s)])
    total_s = cum_s[-1]
    target_s = np.linspace(0.0, total_s, n_nodes, endpoint=False)

    x = np.interp(target_s, cum_s, np.append(x_s, x_s[0]))
    y = np.interp(target_s, cum_s, np.append(y_s, y_s[0]))
    q_nodes = np.interp(target_s, cum_s, np.append(q_f, q_f[0]))

    tx = np.roll(x, -1) - np.roll(x, 1)
    ty = np.roll(y, -1) - np.roll(y, 1)
    t_norm = np.hypot(tx, ty) + 1e-12
    tx /= t_norm
    ty /= t_norm

    n1_x, n1_y = ty, -tx
    n2_x, n2_y = -ty, tx
    c_x = float(np.mean(x))
    c_y = float(np.mean(y))
    dot1 = float(np.sum((x - c_x) * n1_x + (y - c_y) * n1_y))
    normals_local = np.column_stack((n1_x, n1_y)) if dot1 >= 0.0 else np.column_stack((n2_x, n2_y))

    local_hull = np.column_stack((x, y))
    rot_hull = rotate_2d(local_hull, hull_angle)
    normals = rotate_2d(normals_local, hull_angle)

    hull_pos = center_xy[None, :] + rot_hull
    hull_ions = hull_pos - normals * (SURFACE_DIPOLE_OFFSET * 0.5)
    hull_elecs = hull_pos + normals * (SURFACE_DIPOLE_OFFSET * 0.5)

    running_weights = None
    return hull_pos, hull_ions, hull_elecs, normals, running_weights, length_scale


def _compute_hull_moment_of_inertia(
    hull_pos: np.ndarray,
    hull_center: np.ndarray,
    shell_mass: float,
    internal_world: np.ndarray,
    internal_mass: float,
) -> float:
    i_shell = 0.0
    if len(hull_pos) > 0 and shell_mass > 0.0:
        r_s = hull_pos - hull_center[None, :]
        i_shell = (shell_mass / len(hull_pos)) * float(np.sum(np.sum(r_s * r_s, axis=1)))

    i_int = 0.0
    if len(internal_world) > 0 and internal_mass > 0.0:
        r_i = internal_world - hull_center[None, :]
        i_int = (internal_mass / len(internal_world)) * float(np.sum(np.sum(r_i * r_i, axis=1)))

    return max(i_shell + i_int, 1e-4)



# ----------------------------- Magnetic Field & Boris Pusher (MHD) -----------------------------

def _parse_mag_mode(mag_mode) -> str:
    """Normalizes Gradio/API magnetic pumping mode label to 'off', 'magnetosonic', or 'alfvenic'."""
    if not isinstance(mag_mode, str):
        return "off"
    low = mag_mode.strip().lower()
    if "magnetosonic" in low or "магнитозвук" in low:
        return "magnetosonic"
    if "alfv" in low or "альфвен" in low:
        return "alfvenic"
    return "off"


def evaluate_magnetic_field(
    pts_world: np.ndarray,
    hull_center: np.ndarray,
    hull_angle: float,
    phase: float,
    wavelength: float,
    hull_geom: dict,
    mag_mode: str = "Off",
    b_strength: float = 0.0,
    b_mod_depth: float = 0.8,
    is_jellyfish: bool = False,
    mode: str = "Peristaltic — worm wave",
    amplitude: float = 0.0,
    sharpness: float = 0.0,
) -> np.ndarray:
    """
    Evaluates the 3D magnetic field B(x, y, t) = (Bx, By, Bz) in world coordinates
    at arbitrary 2D points `pts_world` (shape (N, 2)), respecting MIC periodic
    boundaries and smoothly decaying to zero for r >= 1.5 * L to avoid wrap-around
    self-interaction.
    """
    pts = np.asarray(pts_world, dtype=float)
    n_pts = len(pts)
    mode_key = _parse_mag_mode(mag_mode)
    b0 = float(b_strength)
    if n_pts == 0 or mode_key == "off" or abs(b0) <= 1e-12:
        return np.zeros((n_pts, 3), dtype=float)

    hull_c = np.asarray(hull_center, dtype=float)
    rel = minimum_image(pts - hull_c[None, :])
    loc = rotate_2d(rel, -float(hull_angle))
    x_loc = loc[:, 0]
    y_loc = loc[:, 1]

    L = max(float(hull_geom.get("length", HULL_LENGTH)), 1e-6)
    half_L = 0.5 * L
    r_max = max(float(hull_geom.get("r_max", HULL_R_MAX)), 1e-6)
    m_b = float(np.clip(b_mod_depth, 0.0, 1.0))

    # Smooth C1 cutoff to zero at r >= 1.5 * L (eliminates periodic wrap-around self-interaction)
    dist = np.hypot(x_loc, y_loc)
    r_start = 1.15 * L
    r_end = 1.50 * L
    t_cut = np.clip((dist - r_start) / max(r_end - r_start, 1e-6), 0.0, 1.0)
    taper = 0.5 * (1.0 + np.cos(np.pi * t_cut))

    # Follow instantaneous flexing/flapping hull deformation as if coils are mounted on the moving body
    amp_val = float(np.clip(amplitude, 0.0, MAX_AMPLITUDE))
    mode_fish = _mode_blend(mode)
    stingray_flag = _is_stingray_mode(mode)
    peristaltic_flag = _is_peristaltic_mode(mode)
    theta_coil = None

    if is_jellyfish:
        y_bell = np.zeros_like(x_loc)
        if amp_val > 1e-6:
            x_n = np.clip(x_loc / half_L, -1.0, 1.0)
            y_bell, _, _, _, _, _ = _evaluate_bacterium_deformation(
                x_n, phase, amp_val, 0.0, sharpness=sharpness,
                wavelength=wavelength, stingray_mode=False,
                peristaltic_mode=False, hull_length=L,
            )
            eps_n = 1e-2
            yb_p, _, _, _, _, _ = _evaluate_bacterium_deformation(
                np.clip(x_n + eps_n, -1.0, 1.0), phase, amp_val, 0.0,
                sharpness=sharpness, wavelength=wavelength,
                stingray_mode=False, peristaltic_mode=False, hull_length=L,
            )
            yb_m, _, _, _, _, _ = _evaluate_bacterium_deformation(
                np.clip(x_n - eps_n, -1.0, 1.0), phase, amp_val, 0.0,
                sharpness=sharpness, wavelength=wavelength,
                stingray_mode=False, peristaltic_mode=False, hull_length=L,
            )
            slope_bell = (yb_p - yb_m) / (2.0 * eps_n * half_L)
            theta_coil = np.arctan(slope_bell)
        u_ax = -(y_loc - y_bell)
        u_perp = x_loc
        ax_len = max(2.0 * r_max, 0.28)
        half_ax = 0.5 * ax_len
        r_ref = max(half_L, 0.45)
        s_coord = np.clip((u_ax + half_ax) / ax_len, 0.0, 1.5)
        wave_arg = float(phase) + 1.5 * np.pi - 1.5 * np.pi * s_coord
    else:
        u_ax = x_loc
        ax_len = L
        half_ax = half_L
        r_ref = r_max
        if amp_val > 1e-6:
            x_n = np.clip(x_loc / half_L, -1.0, 1.0)
            y_c, _, dr_c, _, _, _ = _evaluate_bacterium_deformation(
                x_n, phase, amp_val, mode_fish, sharpness=sharpness,
                wavelength=wavelength, stingray_mode=stingray_flag,
                peristaltic_mode=peristaltic_flag, hull_length=L,
            )
            if peristaltic_flag:
                u_perp = y_loc
                r_ref = np.maximum(0.05, r_max + dr_c)
            else:
                eps_n = 1e-2
                yc_p, _, _, _, _, _ = _evaluate_bacterium_deformation(
                    np.clip(x_n + eps_n, -1.0, 1.0), phase, amp_val, mode_fish,
                    sharpness=sharpness, wavelength=wavelength,
                    stingray_mode=stingray_flag, peristaltic_mode=False, hull_length=L,
                )
                yc_m, _, _, _, _, _ = _evaluate_bacterium_deformation(
                    np.clip(x_n - eps_n, -1.0, 1.0), phase, amp_val, mode_fish,
                    sharpness=sharpness, wavelength=wavelength,
                    stingray_mode=stingray_flag, peristaltic_mode=False, hull_length=L,
                )
                slope_c = (yc_p - yc_m) / (2.0 * eps_n * half_L)
                dx_aft = np.maximum(0.0, x_loc - half_L)
                aft_fade = np.exp(-dx_aft / (0.85 * L))
                y_axis = y_c + slope_c * dx_aft * aft_fade
                slope_axis = slope_c * aft_fade
                u_perp = y_loc - y_axis
                theta_coil = np.arctan(slope_axis)
        else:
            u_perp = y_loc
        s_coord = (u_ax + half_ax) / ax_len
        k_spatial = _wavelength_to_k(wavelength)
        wave_arg = float(phase) - k_spatial * s_coord

    plug_wave = np.clip(np.sin(wave_arg), 0.0, 1.0) ** 2

    if mode_key == "magnetosonic":
        # Pure rectified AC traveling magnetic plug (zero DC bias eliminates stationary bow bumper)
        r_eff = np.maximum(1.3 * r_ref, 0.45) if is_jellyfish else np.maximum(2.6 * r_ref, 0.28)
        aft_du = np.maximum(0.0, u_ax - half_ax)
        r_eff_aft = r_eff * (1.0 + 1.4 * (aft_du / ax_len))
        rise_shift = 0.10 * ax_len if is_jellyfish else 0.20 * ax_len
        rise_width = 0.20 * ax_len if is_jellyfish else 0.14 * ax_len
        rise_nose = 0.5 * (1.0 + np.tanh((u_ax - rise_shift) / rise_width))
        decay_aft = np.exp(-((aft_du / (0.65 * ax_len if is_jellyfish else 0.40 * ax_len)) ** 1.6))
        env_nozzle = rise_nose * decay_aft * np.exp(-((u_perp / r_eff_aft) ** 2)) * taper

        b_z = b0 * env_nozzle * (m_b * plug_wave)
        b_out = np.zeros((n_pts, 3), dtype=float)
        b_out[:, 2] = b_z
        return b_out

    # mode_key == "alfvenic": pure rectified AC traveling plug + diverging aft nozzle
    u_noz = 0.25 * ax_len if is_jellyfish else 0.35 * ax_len
    r_sol = np.maximum(1.2 * r_ref, 0.40) if is_jellyfish else np.maximum(2.2 * r_ref, 0.26)
    noz_span = 0.65 * ax_len
    xi = np.maximum(0.0, (u_ax - u_noz) / noz_span)
    flare = 1.0 + 2.2 * (xi ** 1.35)
    r_noz = r_sol * flare

    rise_nose = 0.5 * (1.0 + np.tanh((u_ax - 0.00 * ax_len) / (0.14 * ax_len)))
    gauss_r = np.exp(-((u_perp / r_noz) ** 2))
    env_long = rise_nose * gauss_r * taper * (m_b * plug_wave)

    b_ax_loc = b0 * (r_sol / r_noz) * env_long
    dflare_du = np.where(
        u_ax > u_noz,
        2.2 * 1.35 * (np.maximum(xi, 1e-6) ** 0.35) / noz_span,
        0.0,
    )
    b_perp_loc = b_ax_loc * (u_perp / np.maximum(r_noz, 1e-6)) * (r_sol * dflare_du)

    wave_mod = np.sin(wave_arg)
    b_z_tilde = b0 * 0.55 * env_long * wave_mod
    b_perp_loc = b_perp_loc + b0 * 0.18 * env_long * wave_mod

    if is_jellyfish:
        # Map (u_ax=-y_loc, u_perp=x_loc) back to (B_x_loc, B_y_loc)
        b_x_loc = b_perp_loc
        b_y_loc = -b_ax_loc
    else:
        b_x_loc = b_ax_loc
        b_y_loc = b_perp_loc

    if theta_coil is not None:
        ct = np.cos(theta_coil)
        st = np.sin(theta_coil)
        bx_r = b_x_loc * ct - b_y_loc * st
        by_r = b_x_loc * st + b_y_loc * ct
        b_x_loc, b_y_loc = bx_r, by_r

    b_xy_world = rotate_2d(np.column_stack((b_x_loc, b_y_loc)), float(hull_angle))
    return np.column_stack((b_xy_world[:, 0], b_xy_world[:, 1], b_z_tilde))


def boris_magnetic_rotation(
    vel: np.ndarray,
    vel_z: np.ndarray,
    charge: np.ndarray,
    mass: np.ndarray,
    b_field: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Energy-conserving 3D Boris velocity rotation in magnetic field B.
    Updates `vel` (vx, vy) and `vel_z` (vz) in place and returns dv (shape (N, 3)).
    """
    if len(vel) == 0:
        return np.zeros((0, 3), dtype=float)
    v_before = np.column_stack((vel[:, 0], vel[:, 1], vel_z))
    qm_half_dt = (charge / np.maximum(mass, 1e-12)) * (0.5 * float(dt))
    t_vec = b_field * qm_half_dt[:, None]
    t2 = np.sum(t_vec * t_vec, axis=1, keepdims=True)
    s_vec = (2.0 * t_vec) / (1.0 + t2)

    v_prime = v_before + np.cross(v_before, t_vec)
    v_after = v_before + np.cross(v_prime, s_vec)

    vel[:, 0] = v_after[:, 0]
    vel[:, 1] = v_after[:, 1]
    vel_z[:] = v_after[:, 2]
    return v_after - v_before



def evaluate_magnetic_mirror_and_faraday_force(
    pts_world: np.ndarray,
    vel: np.ndarray,
    vel_z: np.ndarray,
    mass: np.ndarray,
    hull_center: np.ndarray,
    hull_angle: float,
    phase: float,
    wavelength: float,
    hull_geom: dict,
    mag_mode: str,
    b_strength: float,
    b_mod_depth: float,
    b_soft: float = 0.25,
    mirror_gain: float = 1.0,
    faraday_gain: float = 0.0,
    is_jellyfish: bool = False,
    mode: str = "Peristaltic — worm wave",
    amplitude: float = 0.0,
    sharpness: float = 0.0,
) -> np.ndarray:
    """
    Computes the 2D diamagnetic mirror force F_mirror = -mu * grad(|B|) plus
    the traveling-wave Faraday/ponderomotive push along the stern axis (+x_loc).
    Conserves total linear & angular momentum when paired with exact recoil on the hull.
    """
    if len(pts_world) == 0:
        return np.zeros((0, 2), dtype=float)
    b0 = evaluate_magnetic_field(
        pts_world, hull_center, hull_angle, phase, wavelength, hull_geom,
        mag_mode, b_strength, b_mod_depth, is_jellyfish=is_jellyfish, mode=mode, amplitude=amplitude, sharpness=sharpness,
    )
    b_mag = np.linalg.norm(b0, axis=1)

    h = 0.04
    dx = np.array([h, 0.0])
    dy = np.array([0.0, h])
    bxp = np.linalg.norm(evaluate_magnetic_field(pts_world + dx, hull_center, hull_angle, phase, wavelength, hull_geom, mag_mode, b_strength, b_mod_depth, is_jellyfish=is_jellyfish, mode=mode, amplitude=amplitude, sharpness=sharpness), axis=1)
    bxm = np.linalg.norm(evaluate_magnetic_field(pts_world - dx, hull_center, hull_angle, phase, wavelength, hull_geom, mag_mode, b_strength, b_mod_depth, is_jellyfish=is_jellyfish, mode=mode, amplitude=amplitude, sharpness=sharpness), axis=1)
    byp = np.linalg.norm(evaluate_magnetic_field(pts_world + dy, hull_center, hull_angle, phase, wavelength, hull_geom, mag_mode, b_strength, b_mod_depth, is_jellyfish=is_jellyfish, mode=mode, amplitude=amplitude, sharpness=sharpness), axis=1)
    bym = np.linalg.norm(evaluate_magnetic_field(pts_world - dy, hull_center, hull_angle, phase, wavelength, hull_geom, mag_mode, b_strength, b_mod_depth, is_jellyfish=is_jellyfish, mode=mode, amplitude=amplitude, sharpness=sharpness), axis=1)
    grad_b = np.column_stack(((bxp - bxm) / (2.0 * h), (byp - bym) / (2.0 * h)))

    v3 = np.column_stack((vel[:, 0], vel[:, 1], vel_z))
    b_hat = b0 / np.maximum(b_mag[:, None], 1e-12)
    v_par = np.sum(v3 * b_hat, axis=1)
    v_perp2 = np.maximum(0.0, np.sum(v3 * v3, axis=1) - v_par * v_par)

    mu = (0.5 * mass * v_perp2) / (b_mag + float(b_soft))
    f_total = -float(mirror_gain) * mu[:, None] * grad_b

    if faraday_gain > 0.0:
        dphi = 0.05
        bp = np.linalg.norm(evaluate_magnetic_field(pts_world, hull_center, hull_angle, phase + dphi, wavelength, hull_geom, mag_mode, b_strength, b_mod_depth, is_jellyfish=is_jellyfish, mode=mode, amplitude=amplitude, sharpness=sharpness), axis=1)
        bm = np.linalg.norm(evaluate_magnetic_field(pts_world, hull_center, hull_angle, phase - dphi, wavelength, hull_geom, mag_mode, b_strength, b_mod_depth, is_jellyfish=is_jellyfish, mode=mode, amplitude=amplitude, sharpness=sharpness), axis=1)
        db_dphi = (bp - bm) / (2.0 * dphi)
        aft_unit = [0.0, -1.0] if is_jellyfish else [1.0, 0.0]
        dir_aft = rotate_2d(np.tile([aft_unit], (len(pts_world), 1)), float(hull_angle))
        f_far_mag = float(faraday_gain) * mass * (db_dphi ** 2) / (1.0 + b_mag)
        f_total = f_total + f_far_mag[:, None] * dir_aft

    return f_total


# ============================================================
# PART 2: LBM CFD, POTENTIAL FIELD & CAPSULE VISUALIZATION
# ============================================================

CFD_CMAP = LinearSegmentedColormap.from_list(
    "cfd_multicolor",
    [
        (0.00, "#004d99"),
        (0.10, "#00b7ff"),
        (0.25, "#00ffd0"),
        (0.40, "#00ff66"),
        (0.60, "#dfff00"),
        (0.85, "#ff9a00"),
        (1.00, "#ff2200"),
    ],
    N=512,
)
CFD_CMAP.set_bad(color="#000000")

ION_FLOW_CMAP = LinearSegmentedColormap.from_list(
    "cosmic_ion_plasma_real",
    [
        (0.00, "#000000"),  # Черный космос
        (0.12, "#29050e"),  # Едва заметное красное свечение атомарного кислорода (630 нм)
        (0.26, "#5c112c"),  # Малиново-алый край рекомбинации азота
        (0.42, "#2e145e"),  # Глубокий фиолетовый / индиго
        (0.60, "#16358c"),  # Натуральный ультрамарин (линии N2+)
        (0.80, "#3b76d6"),  # Мягкий голубой без лишней бирюзы
        (0.93, "#a8cbff"),  # Бледно-голубое свечение высокой плотности
        (1.00, "#f5f9ff"),  # Почти белый центр разряда
    ],
    N=256,
)
ION_FLOW_CMAP.set_bad(color="#000000")

ION_COCOON_CMAP = LinearSegmentedColormap.from_list(
    "ion_cocoon_plasma_real",
    [
        (0.00, "#000000"),
        # Полное затухание (почти чёрный)
        (0.12, "#2b0812"),  # Слабый тёмно-малиновый (линия H-альфа, 656 нм)
        (0.24, "#471c13"),  # Приглушённый тёплый оранжевый шлейф
        (0.34, "#3b3219"),  # Лёгкий пыльно-жёлтый переход
        (0.45, "#19382c"),  # Сдержанный изумрудно-зелёный (кислород O I, 557.7 нм)
        (0.58, "#1e1a54"),  # Переход в глубокий индиго и ультрафиолетовый край
        (0.72, "#153ba3"),  # Насыщенный синий (основной ореол азота N2)
        (0.85, "#1d82db"),  # Ярко-голубой (ионизированный азот/кислород)
        (0.94, "#85ecff"),  # Светлый циан высокой энергии
        (1.00, "#ffffff"),  # Ослепительно-белое ядро разряда
    
         
    ],
    N=256,
)
ION_COCOON_CMAP.set_bad(color="#000000")






ION_WAVES_CMAP = LinearSegmentedColormap.from_list(
    "ion_waves_bipolar",
    [
        (0.00, "#6d28d9"),
        (0.28, "#1e1b4b"),
        (0.50, "#02040a"),
        (0.72, "#084c61"),
        (1.00, "#38f9ff"),
    ],
    N=256,
)
ION_WAVES_CMAP.set_bad(color="#000000")

CFD_C = np.array(
    [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
    dtype=int,
)
CFD_W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=float)

_GRID_X = (np.arange(CFD_NX) + 0.5) * (BOX_X / CFD_NX)
_GRID_Y = (np.arange(CFD_NY) + 0.5) * (BOX_Y / CFD_NY)
_GRID_XX, _GRID_YY = np.meshgrid(_GRID_X, _GRID_Y)
_GRID_PTS = np.column_stack((_GRID_XX.ravel(), _GRID_YY.ravel()))

_PHI_X = (np.arange(PHI_NX) + 0.5) * (BOX_X / PHI_NX)
_PHI_Y = (np.arange(PHI_NY) + 0.5) * (BOX_Y / PHI_NY)
_PHI_XX, _PHI_YY = np.meshgrid(_PHI_X, _PHI_Y)
_PHI_PTS = np.column_stack((_PHI_XX.ravel(), _PHI_YY.ravel()))


def compute_electric_potential_grid(
    grid_pts: np.ndarray,
    grid_shape: tuple,
    hull_ions: np.ndarray,
    hull_elecs: np.ndarray,
    hull_ion_q: np.ndarray,
    hull_elec_q: np.ndarray,
    med_pos: np.ndarray,
    med_charge: np.ndarray,
    solid_mask: np.ndarray,
    softening: float = COULOMB_SOFTENING,
) -> np.ndarray:
    """Vectorized electric potential Phi(r) with hull masking."""
    pos_list = []
    q_list = []

    if len(hull_ions) > 0:
        pos_list.append(hull_ions)
        q_list.append(hull_ion_q)
    if len(hull_elecs) > 0:
        pos_list.append(hull_elecs)
        q_list.append(-hull_elec_q)
    if len(med_pos) > 0:
        pos_list.append(med_pos)
        q_list.append(med_charge * 1.15)

    if not pos_list:
        phi = np.zeros(grid_shape, dtype=float)
        phi[solid_mask] = np.nan
        return phi

    all_pos = np.vstack(pos_list)
    all_q = np.concatenate(q_list)

    d = grid_pts[:, None, :] - all_pos[None, :, :]
    d[..., 0] -= BOX_X * np.round(d[..., 0] / BOX_X)
    d[..., 1] -= BOX_Y * np.round(d[..., 1] / BOX_Y)

    r_soft = np.sqrt(np.sum(d * d, axis=2) + softening ** 2)
    phi_flat = (1.0 / r_soft) @ all_q
    phi = np.nan_to_num(phi_flat.reshape(grid_shape), nan=0.0, posinf=0.0, neginf=0.0)
    if np.any(~solid_mask):
        phi = phi - float(np.mean(phi[~solid_mask]))
    phi[solid_mask] = np.nan
    return phi


def _compute_real_ion_flow_field(
    pos: np.ndarray,
    vel: np.ndarray,
    hull_ions: np.ndarray,
    hull_ions_vel: np.ndarray,
    hull_ion_charges: np.ndarray,
    solid: np.ndarray,
    glow_gain: float = 1.0,
):
    """Visualization of medium and shell ion flux density."""
    gain = max(float(glow_gain), 0.001)
    med_ion_pos = pos[0::2]
    med_ion_vel = vel[0::2]
    med_ion_q = np.ones(len(med_ion_pos), dtype=float)
    if len(hull_ions) > 0:
        all_ion_pos = np.vstack([med_ion_pos, hull_ions])
        all_ion_vel = np.vstack([med_ion_vel, hull_ions_vel])
        all_ion_q = np.concatenate([med_ion_q, hull_ion_charges])
    else:
        all_ion_pos = med_ion_pos
        all_ion_vel = med_ion_vel
        all_ion_q = med_ion_q

    if len(all_ion_pos) == 0:
        return np.zeros((CFD_NY, CFD_NX), dtype=float), 0.0, 0.95

    sigma = max(COULOMB_SOFTENING * 0.95, 0.14)
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
    norm_kernel = 1.0 / (2.0 * np.pi * sigma * sigma)
    dx = _GRID_PTS[:, 0:1] - all_ion_pos[None, :, 0]
    dy = _GRID_PTS[:, 1:2] - all_ion_pos[None, :, 1]
    dx -= BOX_X * np.round(dx / BOX_X)
    dy -= BOX_Y * np.round(dy / BOX_Y)
    r2 = dx * dx + dy * dy
    weights = norm_kernel * np.exp(-r2 * inv_2sig2)
    q_weights = weights * all_ion_q[None, :]
    jx = q_weights @ all_ion_vel[:, 0]
    jy = q_weights @ all_ion_vel[:, 1]
    flux_mag = np.hypot(jx, jy)
    ion_speed = np.hypot(all_ion_vel[:, 0], all_ion_vel[:, 1])
    local_agitation = q_weights @ ion_speed
    raw_intensity = (0.80 * flux_mag + 0.20 * local_agitation) * gain
    scale_ref = 1.15
    field = np.tanh((raw_intensity / scale_ref) * 1.15).reshape(CFD_NY, CFD_NX)
    field[solid] = 0.0
    return np.clip(np.nan_to_num(field, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0), 0.0, 0.95


def _compute_ion_cocoon_field(
    pos: np.ndarray,
    vel: np.ndarray,
    hull_pos: np.ndarray,
    hull_ions: np.ndarray,
    hull_elecs: np.ndarray,
    hull_ion_q: np.ndarray,
    hull_elec_q: np.ndarray,
    charge: np.ndarray,
    solid: np.ndarray,
    glow_gain: float = 1.0,
):
    """Ion Cocoon field mode."""
    gain = max(float(glow_gain), 0.01)
    if len(hull_pos) > 0:
        d_hull = _GRID_PTS[:, None, :] - hull_pos[None, :, :]
        d_hull[..., 0] -= BOX_X * np.round(d_hull[..., 0] / BOX_X)
        d_hull[..., 1] -= BOX_Y * np.round(d_hull[..., 1] / BOX_Y)
        min_dist = np.min(np.hypot(d_hull[..., 0], d_hull[..., 1]), axis=1).reshape(CFD_NY, CFD_NX)
    else:
        min_dist = np.full((CFD_NY, CFD_NX), 1.0, dtype=float)

    med_ion_pos = pos[0::2]
    med_ion_vel = vel[0::2]
    if len(med_ion_pos) > 0:
        sigma = 0.24
        dx = _GRID_PTS[:, 0:1] - med_ion_pos[None, :, 0]
        dy = _GRID_PTS[:, 1:2] - med_ion_pos[None, :, 1]
        dx -= BOX_X * np.round(dx / BOX_X)
        dy -= BOX_Y * np.round(dy / BOX_Y)
        w = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)) / (2.0 * np.pi * sigma * sigma)
        jx = (w @ med_ion_vel[:, 0]).reshape(CFD_NY, CFD_NX)
        jy = (w @ med_ion_vel[:, 1]).reshape(CFD_NY, CFD_NX)
        j_mag = np.hypot(jx, jy)
    else:
        j_mag = np.zeros((CFD_NY, CFD_NX), dtype=float)

    phi_grid = compute_electric_potential_grid(
        _GRID_PTS,
        (CFD_NY, CFD_NX),
        hull_ions,
        hull_elecs,
        hull_ion_q,
        hull_elec_q,
        pos,
        charge,
        np.zeros((CFD_NY, CFD_NX), dtype=bool),
        softening=COULOMB_SOFTENING,
    )
    phi_clean = np.nan_to_num(phi_grid, nan=0.0, posinf=0.0, neginf=0.0)
    dx_cell = BOX_X / CFD_NX
    dy_cell = BOX_Y / CFD_NY
    dphi_dy, dphi_dx = np.gradient(phi_clean, dy_cell, dx_cell)
    grad_phi_mag = np.hypot(dphi_dx, dphi_dy)

    lambda_cocoon = 0.34
    alpha = 0.55
    beta = 0.085
    envelope = np.exp(-min_dist / lambda_cocoon)
    raw = envelope * (1.0 + alpha * j_mag + beta * grad_phi_mag) * gain
    field = np.tanh(raw * 0.85)
    field[solid] = 0.0
    return np.clip(np.nan_to_num(field, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0), 0.0, 1.0


def _compute_ion_waves_field(
    pos: np.ndarray,
    cfd_f: np.ndarray,
    solid: np.ndarray,
    glow_gain: float = 1.0,
):
    """Ion Waves field mode."""
    gain = max(float(glow_gain), 0.01)
    sigma = 0.26
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)

    med_ion_pos = pos[0::2]
    med_elec_pos = pos[1::2]

    rho_ion = np.zeros(len(_GRID_PTS), dtype=float)
    rho_elec = np.zeros(len(_GRID_PTS), dtype=float)

    if len(med_ion_pos) > 0:
        d_i = _GRID_PTS[:, None, :] - med_ion_pos[None, :, :]
        d_i[..., 0] -= BOX_X * np.round(d_i[..., 0] / BOX_X)
        d_i[..., 1] -= BOX_Y * np.round(d_i[..., 1] / BOX_Y)
        rho_ion = np.sum(np.exp(-np.sum(d_i * d_i, axis=2) * inv_2sig2), axis=1)

    if len(med_elec_pos) > 0:
        d_e = _GRID_PTS[:, None, :] - med_elec_pos[None, :, :]
        d_e[..., 0] -= BOX_X * np.round(d_e[..., 0] / BOX_X)
        d_e[..., 1] -= BOX_Y * np.round(d_e[..., 1] / BOX_Y)
        rho_elec = np.sum(np.exp(-np.sum(d_e * d_e, axis=2) * inv_2sig2), axis=1)

    gamma = 0.95
    charge_wave = (rho_ion - gamma * rho_elec).reshape(CFD_NY, CFD_NX)

    div_u = np.zeros((CFD_NY, CFD_NX), dtype=float)
    if cfd_f is not None:
        f_clean = np.nan_to_num(cfd_f, nan=0.0, posinf=0.0, neginf=0.0)
        rho_lbm = np.maximum(np.sum(f_clean, axis=0), 1e-6)
        ux = np.clip(np.sum(f_clean * CFD_C[:, 0, None, None], axis=0) / rho_lbm, -0.35, 0.35)
        uy = np.clip(np.sum(f_clean * CFD_C[:, 1, None, None], axis=0) / rho_lbm, -0.35, 0.35)
        dux_dx = 0.5 * (np.roll(ux, -1, axis=1) - np.roll(ux, 1, axis=1)) / (BOX_X / CFD_NX)
        duy_dy = 0.5 * (np.roll(uy, -1, axis=0) - np.roll(uy, 1, axis=0)) / (BOX_Y / CFD_NY)
        div_u = dux_dx + duy_dy

    kappa = 3.2
    w_raw = np.nan_to_num((charge_wave + kappa * div_u) * gain, nan=0.0, posinf=0.0, neginf=0.0)
    if np.any(~solid):
        w_raw = w_raw - float(np.mean(w_raw[~solid]))
        lim = max(float(np.percentile(np.abs(w_raw[~solid]), 98.5)), 0.15)
    else:
        lim = 1.0

    w_norm = np.tanh(w_raw / max(lim, 1e-6))
    w_norm[solid] = 0.0
    return np.clip(np.nan_to_num(w_norm, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0), -1.0, 1.0


def _cfd_equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    usq = ux * ux + uy * uy
    out = np.empty((9, CFD_NY, CFD_NX), dtype=float)
    for k, (cx, cy) in enumerate(CFD_C):
        cu = 3.0 * (cx * ux + cy * uy)
        out[k] = CFD_W[k] * rho * (1.0 + cu + 0.5 * cu * cu - 1.5 * usq)
    return out


def _cfd_init(flow_vx_world: float = 0.0) -> np.ndarray:
    rho = np.ones((CFD_NY, CFD_NX), dtype=float)
    u_lat = float(np.clip(flow_vx_world * DT * (CFD_NX / BOX_X) * 0.08, -0.14, 0.14))
    ux = np.full_like(rho, u_lat)
    uy = np.zeros_like(rho)
    return _cfd_equilibrium(rho, ux, uy)


def _grid_solid_mask(hull: np.ndarray, center: np.ndarray, pts: np.ndarray, shape: tuple) -> np.ndarray:
    if len(hull) < 3:
        return np.zeros(shape, dtype=bool)
    poly = _get_unwrapped_hull_poly(hull, center)
    mask = MplPath(poly, closed=True).contains_points(pts).reshape(shape)
    for sx in (-BOX_X, BOX_X):
        for sy in (-BOX_Y, BOX_Y):
            mask |= MplPath(poly + np.array([sx, sy]), closed=True).contains_points(pts).reshape(shape)
    return mask


def _cfd_solid_mask(hull: np.ndarray, center: np.ndarray) -> np.ndarray:
    return _grid_solid_mask(hull, center, _GRID_PTS, (CFD_NY, CFD_NX))


def _phi_solid_mask(hull: np.ndarray, center: np.ndarray) -> np.ndarray:
    return _grid_solid_mask(hull, center, _PHI_PTS, (PHI_NY, PHI_NX))


def _cfd_wall_velocity_field(solid, hull_prev, hull_curr, center_prev, center_curr, dt):
    wall_ux = np.zeros((CFD_NY, CFD_NX), dtype=float)
    wall_uy = np.zeros((CFD_NY, CFD_NX), dtype=float)
    iy, ix = np.where(solid)
    if len(ix) == 0 or len(hull_curr) == 0:
        return wall_ux, wall_uy
    center_prev = np.asarray(center_prev, dtype=float)
    center_curr = np.asarray(center_curr, dtype=float)
    rel_prev = minimum_image(np.asarray(hull_prev, dtype=float) - center_prev[None, :])
    rel_curr = minimum_image(np.asarray(hull_curr, dtype=float) - center_curr[None, :])
    center_velocity = minimum_image(center_curr - center_prev) / max(float(dt), 1e-12)
    vertex_velocity = center_velocity[None, :] + (rel_curr - rel_prev) / max(float(dt), 1e-12)
    gx = (ix + 0.5) * (BOX_X / CFD_NX)
    gy = (iy + 0.5) * (BOX_Y / CFD_NY)
    grid_pts = np.column_stack((gx, gy))
    grid_rel = minimum_image(grid_pts - center_curr[None, :])
    nearest = np.empty(len(grid_pts), dtype=int)
    chunk = 2048
    for a in range(0, len(grid_pts), chunk):
        b = min(a + chunk, len(grid_pts))
        delta = grid_rel[a:b, None, :] - rel_curr[None, :, :]
        nearest[a:b] = np.argmin(np.sum(delta * delta, axis=2), axis=1)
    lattice_velocity = vertex_velocity[nearest] * DT * (CFD_NX / BOX_X) * 0.08
    lattice_velocity = np.clip(lattice_velocity, -0.22, 0.22)
    wall_ux[iy, ix] = lattice_velocity[:, 0]
    wall_uy[iy, ix] = lattice_velocity[:, 1]
    return wall_ux, wall_uy


def _cfd_step(f, solid, tau, wall_ux, wall_uy, p_damping=0.08, flow_vx_world: float = 0.0):
    f_clean = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
    raw_sum = np.sum(f_clean, axis=0)
    if not np.all(np.isfinite(raw_sum)) or np.any(raw_sum <= 1e-6):
        f_clean = _cfd_init(flow_vx_world)
        raw_sum = np.sum(f_clean, axis=0)

    rho = np.clip(raw_sum, 0.25, 3.0)
    ux = np.clip(np.sum(f_clean * CFD_C[:, 0, None, None], axis=0) / rho, -0.25, 0.25)
    uy = np.clip(np.sum(f_clean * CFD_C[:, 1, None, None], axis=0) / rho, -0.25, 0.25)

    damp = float(np.clip(p_damping, 0.0, 0.95))
    if damp > 0.0:
        rho_damped = np.where(solid, rho, 1.0 + (rho - 1.0) * (1.0 - damp))
        scale = np.clip(rho_damped / rho, 0.1, 2.0)
        f_clean = f_clean * scale[None, :, :]
        rho = rho_damped

    feq = _cfd_equilibrium(rho, ux, uy)
    eff_tau = max(float(tau), 0.55)
    post = f_clean - (f_clean - feq) / eff_tau

    rho_w = np.ones_like(rho)
    ux_w = np.where(solid, np.clip(wall_ux, -0.22, 0.22), ux)
    uy_w = np.where(solid, np.clip(wall_uy, -0.22, 0.22), uy)
    feq_wall = _cfd_equilibrium(rho_w, ux_w, uy_w)
    post[:, solid] = feq_wall[:, solid]

    streamed = np.empty_like(post)
    for k, (cx, cy) in enumerate(CFD_C):
        streamed[k] = np.roll(post[k], shift=(cy, cx), axis=(0, 1))

    if abs(flow_vx_world) > 1e-6:
        u_lat = float(np.clip(flow_vx_world * DT * (CFD_NX / BOX_X) * 0.08, -0.14, 0.14))
        feq_in = _cfd_equilibrium(
            np.ones((CFD_NY, 1)),
            np.full((CFD_NY, 1), u_lat),
            np.zeros((CFD_NY, 1)),
        )
        streamed[:, :, 0] = feq_in[:, :, 0]
        streamed[:, :, -1] = streamed[:, :, -2]

    return np.nan_to_num(streamed, nan=0.0, posinf=0.0, neginf=0.0)


def _cfd_render_field(f, solid, vis_mode, glow_gain=1.0):
    gain = max(float(glow_gain), 0.01)
    f_clean = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
    rho = np.maximum(np.sum(f_clean, axis=0), 1e-6)
    ux = np.sum(f_clean * CFD_C[:, 0, None, None], axis=0) / rho
    uy = np.sum(f_clean * CFD_C[:, 1, None, None], axis=0) / rho

    fluid_mask = ~solid
    if vis_mode == "Pressure":
        data = np.nan_to_num((rho - 1.0) * gain, nan=0.0, posinf=0.0, neginf=0.0)
        if np.any(fluid_mask):
            lim = float(np.percentile(np.abs(data[fluid_mask]), 99.5))
            if not np.isfinite(lim):
                lim = 1e-5
        else:
            lim = 1e-5
        bound = max(lim, 1e-7)
        vmin, vmax = -bound, bound
    else:  # Vortices
        vort = (
            np.roll(uy, -1, axis=1)
            - np.roll(uy, 1, axis=1)
            - np.roll(ux, -1, axis=0)
            + np.roll(ux, 1, axis=0)
        ) * 0.5
        data = np.nan_to_num(np.abs(vort) * gain, nan=0.0, posinf=0.0, neginf=0.0)
        if np.any(fluid_mask):
            p997 = float(np.percentile(data[fluid_mask], 99.7))
            if not np.isfinite(p997):
                p997 = 1e-5
            vmax = max(p997, 1e-7)
        else:
            vmax = 1e-5
        vmin = 0.0

    data = np.asarray(data, dtype=float)
    data[solid] = np.nan
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0), float(vmin), float(vmax)


# ----------------------------- Metallic Capsule Graphics -----------------------------

_U_SHIP = np.linspace(-1.0, 1.0, 96)
_S_WARPED_SHIP = 0.5 * (np.tanh(1.65 * _U_SHIP) / np.tanh(1.65) + 1.0)


def get_ship_x_local(geom: dict = None) -> np.ndarray:
    g = geom if geom is not None else get_hull_geom(False)
    return -g["half_len"] + g["length"] * _S_WARPED_SHIP


SHIP_X_LOCAL = get_ship_x_local()


def to_ship_world(pts_local: np.ndarray, center: np.ndarray, angle: float) -> np.ndarray:
    """Transforms local hull coordinates to world coordinates."""
    if len(pts_local) == 0:
        return pts_local.copy()
    return rotate_2d(pts_local, angle) + center[None, :]

def evaluate_capsule_local_shell(
    mode,
    phase: float,
    amplitude: float,
    sharpness: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    geom: dict = None,
    modal_q=None,
):
    """Evaluates local geometry of the metallic capsule with outer margin covering surface dipoles."""
    g = geom if geom is not None else get_hull_geom(False)
    ship_x_norm = np.clip(
        2.0 * np.clip((get_ship_x_local(g) + g["half_len"]) / max(g["length"], 1e-9), 0.0, 1.0) - 1.0,
        -1.0,
        1.0,
    )
    mode_fish = _mode_blend(mode)
    stingray_mode = _is_stingray_mode(mode)
    peristaltic_mode = _is_peristaltic_mode(mode)
    if modal_q is not None:
        y_center, dr = _evaluate_modal_hull_deformation(
            ship_x_norm, float(modal_q[0]), float(modal_q[1]), mode_fish,
            wavelength=wavelength, stingray_mode=stingray_mode,
            peristaltic_mode=peristaltic_mode,
        )
    else:
        y_center, _, dr, _, _, _ = _evaluate_bacterium_deformation(
            ship_x_norm, phase, float(amplitude), mode_fish, sharpness=sharpness,
            wavelength=wavelength, stingray_mode=stingray_mode,
            peristaltic_mode=peristaltic_mode, hull_length=g["length"],
        )
    visual_margin = SURFACE_DIPOLE_OFFSET * 0.5 + 0.012
    r_prof = np.maximum(
        0.005,
        _bacterium_radius_profile(
            ship_x_norm,
            r_max=g["r_max"] + visual_margin,
            cap_start=g["cap_start"],
        ) + dr,
    )
    r_prof[0] = 0.0
    r_prof[-1] = 0.0
    upper = y_center + r_prof
    lower = y_center - r_prof
    return y_center, upper, lower


def build_metallic_capsule_layers_world(
    x_local: np.ndarray,
    y_center_local: np.ndarray,
    upper_local: np.ndarray,
    lower_local: np.ndarray,
    center: np.ndarray,
    angle: float,
    n_layers: int = CAPSULE_LAYERS,
    power_p: float = 1.6,
    geom: dict = None,
):
    g = geom if geom is not None else get_hull_geom(False)
    t_vals = np.linspace(0.0, 0.94, n_layers)
    polys_world = []
    half_r_up = upper_local - y_center_local
    half_r_lo = y_center_local - lower_local
    x_margin_scale = 1.0 + (SURFACE_DIPOLE_OFFSET * 0.5 + 0.012) / max(g["half_len"], 1e-6)

    for t in t_vals:
        tp = t ** power_p
        scale_y = max(0.02, 1.0 - tp)
        inset = g["r_max"] * tp
        scale_x = max(0.04, (1.0 - inset / max(g["half_len"], 1e-6)) * x_margin_scale)

        x_t = x_local * scale_x
        yc_t = np.interp(x_t, x_local, y_center_local)
        y_up_t = yc_t + scale_y * half_r_up
        y_lo_t = yc_t - scale_y * half_r_lo

        poly_l = np.vstack([
            np.column_stack([x_t, y_up_t]),
            np.column_stack([x_t[::-1], y_lo_t[::-1]]),
        ])
        polys_world.append(to_ship_world(poly_l, center, angle))
    return polys_world


# ============================================================
# CUTAWAY INTERNAL SHIP STRUCTURE (GEOMETRY & VECTOR ARTISTS)
# ============================================================

def _make_rounded_rect_local(x0: float, y0: float, x1: float, y1: float, r: float, n_arc: int = 8) -> np.ndarray:
    r = min(r, 0.45 * (x1 - x0), 0.45 * (y1 - y0))
    pts = []
    for cx, cy, a0, a1 in [
        (x1 - r, y1 - r, 0.0, 0.5 * np.pi),
        (x0 + r, y1 - r, 0.5 * np.pi, np.pi),
        (x0 + r, y0 + r, np.pi, 1.5 * np.pi),
        (x1 - r, y0 + r, 1.5 * np.pi, 2.0 * np.pi),
    ]:
        ang = np.linspace(a0, a1, n_arc)
        pts.append(np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)]))
    return np.vstack(pts)


def _make_circle_local(cx: float, cy: float, r: float, n_pts: int = 28) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    return np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])


def _make_rect_local(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _frame_y_at_x(x_val: np.ndarray, half_len: float, r_max: float, cap_start: float) -> np.ndarray:
    x_norm = np.clip(x_val / max(half_len, 1e-9), -1.0, 1.0)
    return _bacterium_radius_profile(x_norm, r_max=r_max, cap_start=cap_start)


def _evaluate_cutaway_perimeter_points(
    n_pts: int,
    half_len: float,
    r_max: float,
    cap_start: float,
    mode=None,
    phase: float = 0.0,
    amplitude: float = 0.0,
    sharpness: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    deform: bool = False,
) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    s = 0.5 - 0.5 * np.cos(theta)
    x_norm = 2.0 * s - 1.0
    r_prof = _bacterium_radius_profile(x_norm, r_max=r_max, cap_start=cap_start)
    side_sign = np.where(np.sin(theta) >= 0.0, 1.0, -1.0)
    if deform and mode is not None:
        mode_fish = _mode_blend(mode)
        stingray_mode = _is_stingray_mode(mode)
        peristaltic_mode = _is_peristaltic_mode(mode)
        y_c, _, dr, _, _, _ = _evaluate_bacterium_deformation(
            x_norm, phase, float(amplitude), mode_fish,
            sharpness=sharpness, wavelength=wavelength,
            stingray_mode=stingray_mode, peristaltic_mode=peristaltic_mode,
            hull_length=2.0 * half_len,
        )
        y = y_c + side_sign * np.maximum(0.005, r_prof + dr)
    else:
        y = side_sign * r_prof
    x = x_norm * half_len
    return np.column_stack([x, y])


def build_cutaway_ship_artists(ax, visible: bool = False):
    """Creates all matplotlib artists for the internal cutaway ship view."""
    artists = {
        "static_polys": [],    # list of (Patch, local_pts)
        "static_lines": [],    # list of (Line2D, local_pts)
        "skin_outer_poly": None,
        "skin_inner_poly": None,
        "actuator_rods": [],   # list of Line2D
        "actuator_stators": [],# list of Line2D
        "actuator_pads": None, # scatter for skin attachment pads
        "reactor_core_glow": None,
        "reactor_core_inner": None,
    }

    def add_poly(local_pts, facecolor, edgecolor="none", linewidth=0.0, alpha=1.0, zorder=5):
        p = Polygon(
            np.zeros_like(local_pts), closed=True,
            facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth,
            alpha=alpha, zorder=zorder, visible=visible,
        )
        ax.add_patch(p)
        artists["static_polys"].append((p, np.asarray(local_pts, dtype=float)))
        return p

    def add_line(local_pts, color, linewidth=1.2, alpha=1.0, zorder=6, linestyle="-"):
        ln, = ax.plot(
            [], [], color=color, linewidth=linewidth, alpha=alpha,
            linestyle=linestyle, zorder=zorder, visible=visible,
        )
        artists["static_lines"].append((ln, np.asarray(local_pts, dtype=float)))
        return ln

    # 1. Outer flexible skin (drawn dynamically in update)
    artists["skin_outer_poly"] = Polygon(
        np.zeros((10, 2)), closed=True,
        facecolor="#131c26", edgecolor="#e2e8f0", linewidth=2.2,
        alpha=1.0, zorder=4.0, visible=visible,
    )
    ax.add_patch(artists["skin_outer_poly"])

    artists["skin_inner_poly"] = Polygon(
        np.zeros((10, 2)), closed=True,
        facecolor="#0d141d", edgecolor="#64748b", linewidth=1.0,
        alpha=1.0, zorder=4.1, visible=visible,
    )
    ax.add_patch(artists["skin_inner_poly"])

    # 2. Rigid internal titanium geodesic frame (inset by CUTAWAY_AMPLITUDE_GAP)
    f_hl = CUTAWAY_HULL_HALF_LEN - CUTAWAY_AMPLITUDE_GAP     # 2.370
    f_rmax = CUTAWAY_HULL_R_MAX - CUTAWAY_AMPLITUDE_GAP       # 0.570
    f_cap = CUTAWAY_HULL_CAP_START                            # 0.72
    i_hl = f_hl - CUTAWAY_TRUSS_THICKNESS                     # 2.328
    i_rmax = f_rmax - CUTAWAY_TRUSS_THICKNESS                 # 0.528

    frame_outer_pts = _evaluate_cutaway_perimeter_points(160, f_hl, f_rmax, f_cap, deform=False)
    frame_inner_pts = _evaluate_cutaway_perimeter_points(160, i_hl, i_rmax, f_cap, deform=False)

    # Frame dark structural ring & inner cavity
    add_poly(frame_outer_pts, facecolor="#2c3846", edgecolor="#7e8e9f", linewidth=1.3, alpha=0.96, zorder=4.5)
    add_poly(frame_inner_pts, facecolor="#161f2b", edgecolor="#94a3b8", linewidth=1.1, alpha=0.98, zorder=4.6)

    # Geodesic / Warren truss diagonals between outer and inner frame chords
    n_truss = 76
    t_outer = _evaluate_cutaway_perimeter_points(n_truss, f_hl, f_rmax, f_cap, deform=False)
    t_inner = _evaluate_cutaway_perimeter_points(n_truss, i_hl, i_rmax, f_cap, deform=False)
    truss_pts = []
    for k in range(n_truss):
        truss_pts.append(t_outer[k])
        truss_pts.append(t_inner[(k + 1) % n_truss])
    truss_pts.append(t_outer[0])
    add_line(np.array(truss_pts), color="#58687a", linewidth=0.95, alpha=0.9, zorder=4.7)

    # 3. Structural Bulkheads & Main Horizontal Deck
    bulk_x = 1.66
    y_bulk = float(_frame_y_at_x(np.array([bulk_x]), i_hl, i_rmax, f_cap)[0])
    add_line([[-bulk_x, -y_bulk], [-bulk_x, y_bulk]], color="#7a8a9c", linewidth=2.2, zorder=5.5)
    add_line([[bulk_x, -y_bulk], [bulk_x, y_bulk]], color="#7a8a9c", linewidth=2.2, zorder=5.5)

    # Main horizontal deck separating large light-gas bay (top) from lower engineering/cargo/capsule bays
    y_deck = -0.12
    add_line([[-bulk_x, y_deck], [bulk_x, y_deck]], color="#8596a8", linewidth=2.2, zorder=5.5)

    # 4. Segmented Light-Gas Ballonets (8 large compartments occupying >60% of central volume)
    n_ballonets = 8
    bx_edges = np.linspace(-1.63, 1.63, n_ballonets + 1)
    for b_idx in range(n_ballonets):
        bx0 = bx_edges[b_idx] + 0.014
        bx1 = bx_edges[b_idx + 1] - 0.014
        bx_mid = 0.5 * (bx0 + bx1)
        y_top_lim = float(min(_frame_y_at_x(np.array([bx0]), i_hl, i_rmax, f_cap)[0],
                              _frame_y_at_x(np.array([bx1]), i_hl, i_rmax, f_cap)[0])) - 0.018
        by0 = y_deck + 0.025
        by1 = y_top_lim
        # Main gas cell body (silvery-ice blue airship membrane)
        cell_pts = _make_rounded_rect_local(bx0, by0, bx1, by1, r=0.13, n_arc=8)
        add_poly(cell_pts, facecolor="#9cb3c9", edgecolor="#607890", linewidth=1.0, alpha=0.92, zorder=4.9)
        # Upper metallic sheen highlight
        hi_pts = _make_rounded_rect_local(bx0 + 0.026, by0 + 0.22 * (by1 - by0), bx1 - 0.026, by1 - 0.02, r=0.09, n_arc=6)
        add_poly(hi_pts, facecolor="#d6e4f0", edgecolor="none", alpha=0.55, zorder=5.0)
        # Vertical structural restraint strap
        add_line([[bx_mid, by0], [bx_mid, by1]], color="#4d6175", linewidth=0.85, alpha=0.75, zorder=5.1)

    # 5. Symmetrical End Compartments (|x| in [1.66, 2.328], filling full curved frame top-to-bottom & tip)
    def _clip_box_to_frame(x_a: float, y_a: float, x_b: float, y_b: float, side_sign: float, inset: float = 0.008) -> np.ndarray:
        xs_pos = np.linspace(min(x_a, x_b), max(x_a, x_b), 28)
        y_lim = np.maximum(0.0, _frame_y_at_x(xs_pos, i_hl, i_rmax, f_cap) - inset)
        y_top = np.minimum(max(y_a, y_b), y_lim)
        y_bot = np.maximum(min(y_a, y_b), -y_lim)
        valid = y_top > y_bot + 1e-3
        if np.sum(valid) < 2:
            return np.zeros((0, 2), dtype=float)
        xv = xs_pos[valid] * side_sign
        yt = y_top[valid]
        yb = y_bot[valid]
        poly = np.vstack([
            np.column_stack([xv, yt]),
            np.column_stack([xv[::-1], yb[::-1]]),
        ])
        if side_sign < 0:
            poly = poly[::-1]
        return poly

    for side in (-1.0, 1.0):
        # Varied compartment definitions: (x0, y0, x1, y1, bg_color, glow_color, glow_edge, glow_alpha, kind)
        end_rooms = [
            # Top deck: inner living quarters (warm) + outer curved greenhouse/orangery (green)
            (1.665, 0.135, 1.965, 0.530, "#24303e", "#d99b26", "#fde68a", 0.38, "living"),
            (1.970, 0.135, 2.325, 0.530, "#172b24", "#22c55e", "#86efac", 0.36, "greenhouse"),
            # Middle deck: inner mess/living (warm) + outer tip pilot bridge (dark with blue instrument glow)
            (1.665, -0.135, 1.915, 0.130, "#24303e", "#d99b26", "#fde68a", 0.35, "living"),
            (1.920, -0.135, 2.325, 0.130, "#09111c", "#0ea5e9", "#38bdf8", 0.85, "bridge"),
            # Bottom deck: inner living quarters (warm) + outer curved utility/crew bay (warm dim)
            (1.665, -0.530, 2.005, -0.140, "#24303e", "#d99b26", "#fde68a", 0.36, "living"),
            (2.010, -0.530, 2.325, -0.140, "#1f2a37", "#b47820", "#fcd34d", 0.28, "living"),
        ]
        for rx0, ry0, rx1, ry1, bg_c, gl_c, gl_edge, gl_a, kind in end_rooms:
            room_poly = _clip_box_to_frame(rx0, ry0, rx1, ry1, side, inset=0.010)
            if len(room_poly) < 3:
                continue
            add_poly(room_poly, facecolor=bg_c, edgecolor="#64748b", linewidth=1.0, alpha=0.98, zorder=5.0)

            inner_poly = _clip_box_to_frame(rx0 + 0.022, ry0 + 0.022, rx1 - 0.022, ry1 - 0.022, side, inset=0.032)
            if kind == "bridge":
                # Dark pilot bridge with glowing blue instrument consoles & HUD strip
                if len(inner_poly) >= 3:
                    add_poly(inner_poly, facecolor="#0b1626", edgecolor="#1e3a5f", linewidth=0.7, alpha=0.95, zorder=5.1)
                console_poly = _clip_box_to_frame(2.04, -0.055, 2.24, 0.055, side, inset=0.045)
                if len(console_poly) >= 3:
                    add_poly(console_poly, facecolor="#0284c7", edgecolor="#7dd3fc", linewidth=0.8, alpha=0.72, zorder=5.2)
                add_line(
                    [[side * 1.96, -0.07], [side * 1.96, 0.07]],
                    color="#38bdf8", linewidth=1.8, alpha=0.9, zorder=5.3,
                )
            elif kind == "greenhouse":
                # Botanical greenhouse (soft green light + hydroponic plant trays)
                if len(inner_poly) >= 3:
                    add_poly(inner_poly, facecolor=gl_c, edgecolor=gl_edge, linewidth=0.6, alpha=gl_a, zorder=5.1)
                for gy_tray in (0.21, 0.30):
                    tray_poly = _clip_box_to_frame(2.00, gy_tray - 0.012, 2.20, gy_tray + 0.012, side, inset=0.045)
                    if len(tray_poly) >= 3:
                        add_poly(tray_poly, facecolor="#4ade80", edgecolor="none", alpha=0.75, zorder=5.2)
            else:
                # Warm illuminated living quarters
                if len(inner_poly) >= 3:
                    add_poly(inner_poly, facecolor=gl_c, edgecolor=gl_edge, linewidth=0.5, alpha=gl_a, zorder=5.1)

    # 6. Central Engineering Core: Aneutronic p-11B Reactor + High-Voltage Capacitor Banks
    # Reactor chamber (center, upper half of lower bay)
    add_poly(_make_rounded_rect_local(-0.27, -0.275, 0.27, -0.155, r=0.04), facecolor="#3c4a59", edgecolor="#94a3b8", linewidth=1.1, zorder=5.3)
    # Toroidal magnetic coils along reactor
    for rx in np.linspace(-0.22, 0.22, 7):
        add_poly(_make_rect_local(rx - 0.012, -0.285, rx + 0.012, -0.145), facecolor="#b4692e", edgecolor="#e09f5a", linewidth=0.5, zorder=5.4)

    # Pulsing plasma core (updated dynamically in update)
    core_glow_pts = _make_rounded_rect_local(-0.18, -0.245, 0.18, -0.185, r=0.025)
    artists["reactor_core_glow"] = Polygon(
        np.zeros_like(core_glow_pts), closed=True,
        facecolor="#f97316", edgecolor="none", alpha=0.75, zorder=5.5, visible=visible,
    )
    ax.add_patch(artists["reactor_core_glow"])
    artists["static_polys"].append((artists["reactor_core_glow"], core_glow_pts))

    core_in_pts = _make_rounded_rect_local(-0.12, -0.230, 0.12, -0.200, r=0.012)
    artists["reactor_core_inner"] = Polygon(
        np.zeros_like(core_in_pts), closed=True,
        facecolor="#fef08a", edgecolor="none", alpha=0.95, zorder=5.6, visible=visible,
    )
    ax.add_patch(artists["reactor_core_inner"])
    artists["static_polys"].append((artists["reactor_core_inner"], core_in_pts))

    # Flanking High-Voltage Capacitor Banks & Copper Power Busbars
    for side in (-1.0, 1.0):
        bx0, bx1 = sorted([side * 0.29, side * 0.37])
        add_poly(_make_rect_local(bx0, -0.285, bx1, -0.145), facecolor="#435364", edgecolor="#94a3b8", linewidth=0.8, zorder=5.3)
        # Copper power conduit running symmetrically outward to the new bulkhead
        cx0, cx1 = sorted([side * 0.37, side * 1.64])
        add_line([[cx0, -0.195], [cx1, -0.195]], color="#c97a3a", linewidth=2.0, alpha=0.92, zorder=5.4)
        add_line([[cx0, -0.235], [cx1, -0.235]], color="#7aa2c4", linewidth=1.4, alpha=0.85, zorder=5.4)

    # 7. Central Cargo Bay (directly below reactor)
    add_poly(_make_rect_local(-0.34, -0.50, 0.34, -0.305), facecolor="#1c2633", edgecolor="#7a8a9c", linewidth=1.2, zorder=5.1)
    # Overhead gantry crane beam
    add_line([[-0.32, -0.325], [0.32, -0.325]], color="#cbd5e1", linewidth=1.6, zorder=5.3)
    # Cargo containers
    add_poly(_make_rect_local(-0.27, -0.49, -0.11, -0.39), facecolor="#4b5e73", edgecolor="#94a3b8", linewidth=0.7, zorder=5.2)
    add_poly(_make_rect_local(-0.08, -0.49, 0.09, -0.37), facecolor="#8c5a2b", edgecolor="#d49b63", linewidth=0.7, zorder=5.2)
    add_poly(_make_rect_local(0.12, -0.49, 0.27, -0.40), facecolor="#58697a", edgecolor="#94a3b8", linewidth=0.7, zorder=5.2)
    # Bottom cargo hatch outline
    add_line([[-0.22, -0.515], [0.22, -0.515]], color="#cbd5e1", linewidth=2.0, zorder=5.5)

    # 8. Flanking Spherical Capsule Bays (symmetrical left & right of cargo bay, pure ideal spheres)
    for side in (-1.0, 1.0):
        bay_x0, bay_x1 = sorted([side * 0.38, side * 0.85])
        add_poly(_make_rect_local(bay_x0, -0.50, bay_x1, -0.295), facecolor="#1a2430", edgecolor="#6c7d90", linewidth=1.0, zorder=5.1)
        for cap_cx in (side * 0.51, side * 0.72):
            cap_cy = -0.402
            cap_r = 0.072
            # Pure ideal metallic sphere (no equatorial stripe, no blue dot)
            add_poly(_make_circle_local(cap_cx, cap_cy, cap_r), facecolor="#7d91a6", edgecolor="#cbd5e1", linewidth=0.9, zorder=5.3)
            # Soft spherical specular highlight
            add_poly(_make_circle_local(cap_cx - 0.018, cap_cy + 0.018, cap_r * 0.42), facecolor="#dce6f0", edgecolor="none", alpha=0.60, zorder=5.4)
            # Drop hatch cradle below capsule
            add_line([[cap_cx - 0.06, -0.505], [cap_cx + 0.06, -0.505]], color="#94a3b8", linewidth=1.5, zorder=5.4)

    # 9. Outer Symmetrical Compressors/Thermal Units (near capsules) & High-Pressure Tanks (near living quarters)
    for side in (-1.0, 1.0):
        # Compressor & gas liquefaction unit (near capsules)
        cx0, cx1 = sorted([side * 0.88, side * 1.05])
        add_poly(_make_rect_local(cx0, -0.48, cx1, -0.28), facecolor="#445464", edgecolor="#8a9bae", linewidth=0.8, zorder=5.2)
        px = side * 0.965
        add_line([[px, -0.28], [px, y_deck + 0.025]], color="#94a3b8", linewidth=1.5, zorder=5.4)

        # Auxiliary thermal heat-exchanger & cryo-pump module (next to compressor)
        ax0, ax1 = sorted([side * 1.07, side * 1.25])
        add_poly(_make_rect_local(ax0, -0.49, ax1, -0.275), facecolor="#334252", edgecolor="#7e8e9f", linewidth=0.8, zorder=5.2)
        for fy in (-0.43, -0.38, -0.33):
            add_line([[ax0 + 0.02, fy], [ax1 - 0.02, fy]], color="#c97a3a", linewidth=1.2, alpha=0.85, zorder=5.3)
        mx = side * 1.16
        add_line([[mx, -0.275], [mx, y_deck + 0.025]], color="#7aa2c4", linewidth=1.3, zorder=5.4)

        # Stack of 3 horizontal high-pressure balancing tanks (shifted outward toward living quarters)
        tx0, tx1 = sorted([side * 1.27, side * 1.63])
        for ty in (-0.455, -0.385, -0.315):
            add_poly(_make_rounded_rect_local(tx0, ty - 0.026, tx1, ty + 0.026, r=0.024), facecolor="#6f8398", edgecolor="#b8c8d8", linewidth=0.7, zorder=5.2)
            add_line([[tx0 + 0.03, ty + 0.010], [tx1 - 0.03, ty + 0.010]], color="#e2e8f0", linewidth=0.9, alpha=0.7, zorder=5.3)

    # 10. Dynamic Perimeter VCM Actuators (connecting rigid frame to flexing outer skin)
    for _ in range(CUTAWAY_N_ACTUATORS):
        stator_ln, = ax.plot([], [], color="#c97a3a", linewidth=3.2, solid_capstyle="butt", zorder=6.0, visible=visible)
        rod_ln, = ax.plot([], [], color="#e2e8f0", linewidth=1.4, solid_capstyle="round", zorder=6.1, visible=visible)
        artists["actuator_stators"].append(stator_ln)
        artists["actuator_rods"].append(rod_ln)

    artists["actuator_pads"] = ax.scatter([], [], s=14, c="#cbd5e1", edgecolors="#334155", linewidths=0.5, zorder=6.2, visible=visible)
    return artists


def update_cutaway_ship_artists(
    artists: dict,
    visible: bool,
    mode,
    phase: float,
    amplitude: float,
    center: np.ndarray,
    angle: float,
    sharpness: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
):
    if not visible:
        for p, _ in artists["static_polys"]:
            p.set_visible(False)
        for ln, _ in artists["static_lines"]:
            ln.set_visible(False)
        artists["skin_outer_poly"].set_visible(False)
        artists["skin_inner_poly"].set_visible(False)
        for ln in artists["actuator_stators"]:
            ln.set_visible(False)
        for ln in artists["actuator_rods"]:
            ln.set_visible(False)
        artists["actuator_pads"].set_visible(False)
        return []

    # 1. Update all rigid internal polygons & lines
    for p, loc_pts in artists["static_polys"]:
        p.set_xy(to_ship_world(loc_pts, center, angle))
        p.set_visible(True)
    for ln, loc_pts in artists["static_lines"]:
        w_pts = to_ship_world(loc_pts, center, angle)
        ln.set_data(w_pts[:, 0], w_pts[:, 1])
        ln.set_visible(True)

    # Subtle reactor core pulse with wave phase
    pulse = 0.55 + 0.40 * (0.5 + 0.5 * np.sin(2.0 * phase))
    artists["reactor_core_glow"].set_alpha(float(pulse))

    # 2. Update flexing outer metallic skin
    visual_margin = SURFACE_DIPOLE_OFFSET * 0.5 + 0.012
    skin_r_outer = CUTAWAY_HULL_R_MAX + visual_margin
    skin_r_inner = skin_r_outer - 0.018
    skin_outer_l = _evaluate_cutaway_perimeter_points(
        180, CUTAWAY_HULL_HALF_LEN, skin_r_outer, CUTAWAY_HULL_CAP_START,
        mode=mode, phase=phase, amplitude=amplitude,
        sharpness=sharpness, wavelength=wavelength, deform=True,
    )
    skin_inner_l = _evaluate_cutaway_perimeter_points(
        180, CUTAWAY_HULL_HALF_LEN - 0.018, skin_r_inner, CUTAWAY_HULL_CAP_START,
        mode=mode, phase=phase, amplitude=amplitude,
        sharpness=sharpness, wavelength=wavelength, deform=True,
    )
    artists["skin_outer_poly"].set_xy(to_ship_world(skin_outer_l, center, angle))
    artists["skin_outer_poly"].set_visible(True)
    artists["skin_inner_poly"].set_xy(to_ship_world(skin_inner_l, center, angle))
    artists["skin_inner_poly"].set_visible(True)

    # 3. Update perimeter VCM actuators bridging rigid frame -> flexing skin
    f_hl = CUTAWAY_HULL_HALF_LEN - CUTAWAY_AMPLITUDE_GAP
    f_rmax = CUTAWAY_HULL_R_MAX - CUTAWAY_AMPLITUDE_GAP
    p_frame_l = _evaluate_cutaway_perimeter_points(
        CUTAWAY_N_ACTUATORS, f_hl, f_rmax, CUTAWAY_HULL_CAP_START, deform=False
    )
    p_skin_l = _evaluate_cutaway_perimeter_points(
        CUTAWAY_N_ACTUATORS, CUTAWAY_HULL_HALF_LEN - 0.016, skin_r_inner, CUTAWAY_HULL_CAP_START,
        mode=mode, phase=phase, amplitude=amplitude,
        sharpness=sharpness, wavelength=wavelength, deform=True,
    )
    p_frame_w = to_ship_world(p_frame_l, center, angle)
    p_skin_w = to_ship_world(p_skin_l, center, angle)

    for k in range(CUTAWAY_N_ACTUATORS):
        pf = p_frame_w[k]
        ps = p_skin_w[k]
        vec = ps - pf
        dist = float(np.hypot(vec[0], vec[1]))
        if dist > 1e-6:
            u_vec = vec / dist
            stator_end = pf + u_vec * min(0.028, 0.42 * dist)
        else:
            stator_end = pf
        artists["actuator_stators"][k].set_data([pf[0], stator_end[0]], [pf[1], stator_end[1]])
        artists["actuator_stators"][k].set_visible(True)
        artists["actuator_rods"][k].set_data([stator_end[0], ps[0]], [stator_end[1], ps[1]])
        artists["actuator_rods"][k].set_visible(True)

    artists["actuator_pads"].set_offsets(p_skin_w)
    artists["actuator_pads"].set_visible(True)

    changed = (
        [artists["skin_outer_poly"], artists["skin_inner_poly"], artists["actuator_pads"]]
        + [p for p, _ in artists["static_polys"]]
        + [ln for ln, _ in artists["static_lines"]]
        + artists["actuator_stators"]
        + artists["actuator_rods"]
    )
    return changed



        

# ============================================================
# PART 3: PHYSICS ENGINE (VELOCITY-VERLET, PBC & WIND TUNNEL)
# ============================================================
def initialize_medium(
    n_pairs: int,
    seed: int,
    medium_temp: float,
    flow_vx: float = 0.0,
    hull_poly: np.ndarray = None,
):
    """Естественное равновесное распределение зарядов в невозмущенной среде (без кристаллизации и без стартового удара)."""
    rng = np.random.default_rng(int(seed))
    n = max(1, int(n_pairs))
    total = 2 * n

    # 1. Стратифицированная случайная расстановка (естественный вид без больших пустот)
    nx = max(2, int(np.ceil(np.sqrt(total * 2.2 * (BOX_X / BOX_Y)))))
    ny = max(2, int(np.ceil((total * 2.2) / nx)))
    dx, dy = BOX_X / nx, BOX_Y / ny
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))

    grid_pts = np.column_stack((
        (gx.ravel() + 0.5 + rng.uniform(-0.42, 0.42, nx * ny)) * dx,
        (gy.ravel() + 0.5 + rng.uniform(-0.42, 0.42, nx * ny)) * dy,
    )) % np.array([BOX_X, BOX_Y])

    if hull_poly is not None and len(hull_poly) >= 3:
        outside = ~_point_in_polygon_mask(grid_pts, hull_poly)
        grid_pts = grid_pts[outside]

    # Случайная выборка без повторений (если точек хватает)
    replace_flag = len(grid_pts) < total
    chosen = grid_pts[rng.choice(len(grid_pts), size=total, replace=replace_flag)]

    pos = chosen.copy()
    charge = np.tile([1.0, -1.0], n)
    species = np.tile([0, 1], n)
    mass = np.tile([PARTICLE_MASS, ELECTRON_MASS], n)

    # 2. Короткая релаксация координат (убирает случайные сближения, сохраняя естественный хаос)
    for _ in range(12):
        f_rel = pairwise_medium_forces(pos, charge, species)
        # Нормируем смещение, чтобы частицы мягко встали на равновесные дистанции без разлета
        f_norm = np.linalg.norm(f_rel, axis=1, keepdims=True)
        step_dir = np.where(f_norm > 1e-9, f_rel / np.maximum(f_norm, 1e-9), 0.0)
        step_size = np.minimum(0.03, 0.15 * f_norm)
        pos = (pos + step_dir * step_size) % np.array([BOX_X, BOX_Y])

        # Не пускаем частицы внутрь контура корабля при релаксации
        if hull_poly is not None and len(hull_poly) >= 3:
            inside = _point_in_polygon_mask(pos, hull_poly)
            if np.any(inside):
                pos[inside] = rng.uniform([0.0, 0.0], [BOX_X, BOX_Y], size=(int(np.sum(inside)), 2))

    # 3. Чисто тепловые скорости Максвелла с нулевым суммарным импульсом среды
    t_init = max(0.0, float(medium_temp))
    v_std = np.sqrt(t_init / np.maximum(mass, 1e-12))[:, None]
    vel = rng.normal(0.0, 1.0, pos.shape) * v_std
    p_cm = np.sum(mass[:, None] * vel, axis=0) / np.sum(mass)
    vel -= p_cm[None, :]
    vel[:, 0] += float(flow_vx)

    return pos, vel, charge, mass, species


def run_simulation(
    mode: str,
    density: float,
    scale_pairs_by_density: bool,
    surface_density: float,
    body_mass_scale: float,
    damping_val: float,
    medium_temp: float,
    frequency: float,
    amplitude: float,
    frames: int,
    n_pairs: int,
    seed: int,
    env_mode: str,
    wind_speed: float,
    cfd_vis_mode: str,
    cfd_glow_gain: float,
    show_dynamic_field: bool = True,
    disable_pitch_rotation: bool = False,
    sharpness: float = 0.0,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    show_internal_cutaway: bool = False,
    hull_shape: str = DEFAULT_HULL_SHAPE,
    charge_mod_depth: float = 1.0,
    pos_phase_shift: float = 0.40,
    nose_pos_suppress: float = 0.75,
    mag_mode: str = "Off",
    b_strength: float = 0.0,
    b_mod_depth: float = 0.8,
    show_mag_field: bool = False,
    deform_with_hull: bool = True,
    passive_resonator: bool = False,
    res_omega_ratio: float = 0.5,
    res_damping: float = 0.25,
    res_mass_frac: float = 0.35,
):
    """Integrates the coupled 'medium + ship/bacterium' trajectory."""
    hull_geom = get_hull_geom(bool(show_internal_cutaway), hull_shape=hull_shape)
    no_pitch = bool(disable_pitch_rotation)
    # Lateral axis: horizontal (X=0) for jellyfish, vertical (Y=1) for all other modes
    lock_lateral_axis = (0 if _mode_blend(mode) < 0.5 else 1) if no_pitch else None
    amplitude = float(np.clip(amplitude, 0.0, MAX_AMPLITUDE)) if bool(deform_with_hull) else 0.0
    wavelength = float(np.clip(wavelength, 0.25, 2.0))
    n_hull_nodes = max(0, int(round(HULL_NODES_BASE * float(surface_density))))
    damping_coeff = float(np.clip(damping_val, 0.0, 1.0))
    medium_temp_val = float(np.clip(medium_temp, 0.0, MEDIUM_TEMP_MAX))
    glow_gain_val = max(0.001, float(cfd_glow_gain))
    is_jellyfish = (_mode_blend(mode) < 0.5)
    n_frames = max(10, int(frames))

    is_wind_tunnel = isinstance(env_mode, str) and ("wind" in env_mode.lower() or "продувк" in env_mode.lower())
    flow_vx = float(wind_speed) if is_wind_tunnel else 0.0

    if bool(scale_pairs_by_density):
        effective_pairs = max(4, int(round(float(n_pairs) * (float(density) / 0.2))))
        effective_pairs = min(effective_pairs, 300)
    else:
        effective_pairs = max(1, min(int(n_pairs), 300))

    heat_rng = np.random.default_rng(int(seed) + 100003)
    spawn_rng = np.random.default_rng(int(seed) + 555)

    n_internal_particles = max(0, int(round(INTERNAL_PARTICLES_BASE * float(body_mass_scale))))
    internal_norm = generate_internal_particles_local(n_internal_particles, geom=hull_geom)

    shell_mass = float(n_hull_nodes) * (PARTICLE_MASS + ELECTRON_MASS) * HULL_MASS_MULTIPLIER
    internal_mass = float(n_internal_particles) * PARTICLE_MASS
    hull_mass = shell_mass + internal_mass
        # --- РАЗДЕЛЕНИЕ СТАРТОВОЙ ПОЗИЦИИ ДЛЯ ПРОДУВКИ И СВОБОДНОГО ПОЛЁТА ---
    if bool(show_internal_cutaway) or is_wind_tunnel:
        # В режиме внутреннего разреза и в аэродинамической трубе корабль строго по центру
        init_x = HULL_INIT_X
        init_y = HULL_INIT_Y
    else:
        # В свободном полёте:
        if _mode_blend(mode) >= 0.5:
            # Рыба плывёт влево: ставим у правого края с безопасным отступом от хвоста
            margin_x = 0.25
            init_x = BOX_X - hull_geom["half_len"] - margin_x
            init_y = HULL_INIT_Y
        else:
            # Медуза остаётся строго по центру
            init_x = HULL_INIT_X
            init_y = HULL_INIT_Y

    hull_center = np.array([init_x, init_y], dtype=float)
    # --------------------------------------------------------------------


    #hull_center = np.array([HULL_INIT_X, HULL_INIT_Y], dtype=float)
    hull_vel = np.zeros(2, dtype=float)
    hull_angle = 0.0
    hull_omega = 0.0
    phase = 0.0
    surf_weight = 1.0 if n_hull_nodes > 0 else 0.0

    use_resonator = bool(passive_resonator) and bool(deform_with_hull)
    res_q1 = res_q2 = res_dq1 = res_dq2 = 0.0
    res_omega_0 = max(0.05, float(res_omega_ratio)) * 2.0 * np.pi * max(float(frequency), 1e-4)
    res_zeta = float(np.clip(res_damping, 0.02, 2.0))
    res_m_eff = max(hull_mass * float(np.clip(res_mass_frac, 0.05, 5.0)), 1.0)
    if _is_peristaltic_mode(mode):
        res_q_max = 0.09 * MAX_AMPLITUDE
        res_amp_scale = 0.09
    elif _mode_blend(mode) < 0.5:
        res_q_max = 0.22 * MAX_AMPLITUDE
        res_amp_scale = 0.22
    else:
        res_q_max = 0.16 * MAX_AMPLITUDE
        res_amp_scale = 0.16

    pvdf_state = None
    collision_nodes = max(n_hull_nodes, 140)
    hull_pos0, hull_ions0, _, _, _, _ = make_hull_nodes(
        mode, phase, float(amplitude), collision_nodes,
        running_charges=False, center_xy=hull_center, hull_angle=hull_angle,
        sharpness=float(sharpness),
        wavelength=wavelength,
        geom=hull_geom,
        pvdf_state=pvdf_state,
        dt_step=DT,
    )
    prev_geom_local = rotate_2d(minimum_image(hull_pos0 - hull_center[None, :]), -hull_angle)

    pos, vel, charge, mass, species = initialize_medium(
        effective_pairs, seed, medium_temp_val, flow_vx=flow_vx, hull_poly=hull_pos0
    )
    mag_mode_key = _parse_mag_mode(mag_mode)
    b_strength_val = float(b_strength)
    b_mod_depth_val = float(np.clip(b_mod_depth, 0.0, 1.0))
    mag_active = (mag_mode_key != "off") and (abs(b_strength_val) > 1e-12)
    vel_z = None
    vz_rng = None
    if mag_active:
        vz_rng = np.random.default_rng(int(seed) + 200007)
        if medium_temp_val > 0.0:
            v_std_z = np.sqrt(medium_temp_val / np.maximum(mass, 1e-12))
            vel_z = vz_rng.normal(0.0, 1.0, size=len(pos)) * v_std_z
        else:
            vel_z = np.zeros(len(pos), dtype=float)

    n_trails = min(24, len(pos))
    trails_buf = [[pos[k].copy()] for k in range(n_trails)]

    cfd_enabled = cfd_vis_mode not in ("Off", "MHD Reconnection")
    is_ion_flow_mode = cfd_vis_mode == "Ion Flow"
    is_ion_cocoon_mode = cfd_vis_mode == "Ion Cocoon"
    is_ion_waves_mode = cfd_vis_mode == "Ion Waves"
    use_lbm_cfd = cfd_enabled and (cfd_vis_mode in ("Vortices", "Pressure", "Ion Waves"))

    cfd_f = _cfd_init(flow_vx) if use_lbm_cfd else None
    cfd_tau = float(np.clip(0.58 + 0.08 * (damping_coeff / max(DAMPING, 1e-9) - 1.0), 0.55, 0.95))

    trajectory = []
    steps = n_frames * SUBSTEPS_PER_FRAME
    prev_hull_cfd = hull_pos0.copy()
    prev_center_cfd = hull_center.copy()
    prev_hull_ions_frame = hull_ions0.copy() if n_hull_nodes == collision_nodes else None

    for step in range(steps):
        if step % SUBSTEPS_PER_FRAME == 0 and n_hull_nodes > 0:
            if prev_hull_ions_frame is None:
                _, prev_hull_ions_frame, _, _, _, _ = make_hull_nodes(
                    mode, phase, float(amplitude), n_hull_nodes,
                    running_charges=False, center_xy=hull_center, hull_angle=hull_angle,
                    sharpness=float(sharpness),
                    wavelength=wavelength,
                    geom=hull_geom,
                )

        phase += 2.0 * np.pi * float(frequency) * DT

        # 1. Один расчёт геометрии на весь подшаг + сохранение локальных координат для быстрого поворота
        if use_resonator:
            hull_pos, hull_ions, hull_elecs, _, run_w, len_scale = make_hull_nodes_modal(
                mode, res_q1, res_q2, n_hull_nodes,
                center_xy=hull_center, hull_angle=hull_angle,
                wavelength=wavelength, geom=hull_geom,
            )
        else:
            hull_pos, hull_ions, hull_elecs, _, run_w, len_scale = make_hull_nodes(
                mode, phase, float(amplitude), n_hull_nodes,
                running_charges=False, center_xy=hull_center, hull_angle=hull_angle,
                sharpness=float(sharpness),
                wavelength=wavelength,
                geom=hull_geom,
                pvdf_state=pvdf_state,
                dt_step=DT,
            )
        if n_hull_nodes > 0:
            base_hull_local = rotate_2d(hull_pos - hull_center[None, :], -hull_angle)
            base_ions_local = rotate_2d(hull_ions - hull_center[None, :], -hull_angle)
            base_elecs_local = rotate_2d(hull_elecs - hull_center[None, :], -hull_angle)

        if n_hull_nodes >= collision_nodes:
            geom_hull_pos = hull_pos
            curr_geom_local = base_hull_local
        else:
            if use_resonator:
                geom_hull_pos = make_hull_nodes_modal(
                    mode, res_q1, res_q2, collision_nodes,
                    center_xy=hull_center, hull_angle=hull_angle,
                    wavelength=wavelength, geom=hull_geom,
                )[0]
            else:
                geom_hull_pos = make_hull_nodes(
                    mode, phase, float(amplitude), collision_nodes,
                    running_charges=False, center_xy=hull_center, hull_angle=hull_angle,
                    sharpness=float(sharpness),
                    wavelength=wavelength,
                    geom=hull_geom,
                )[0]
            curr_geom_local = rotate_2d(minimum_image(geom_hull_pos - hull_center[None, :]), -hull_angle)

        v_deform_local = (curr_geom_local - prev_geom_local) / max(DT, 1e-12)
        prev_geom_local = curr_geom_local
        hull_deform_vel = rotate_2d(v_deform_local, hull_angle)

        internal_world = evaluate_internal_particles_world(
            internal_norm, mode, phase, float(amplitude), hull_center, hull_angle, len_scale,
            sharpness=float(sharpness),
            wavelength=wavelength,
            geom=hull_geom,
        )
        hull_inertia = _compute_hull_moment_of_inertia(
            geom_hull_pos, hull_center, shell_mass, internal_world, internal_mass
        )

        force = pairwise_medium_forces(pos, charge, species)
        hull_force = np.zeros(2, dtype=float)
        hull_torque = 0.0
        wave_coords_nodes = (
            _compute_hull_wave_coords(
                hull_pos, hull_center, hull_angle, hull_geom["length"], is_jellyfish=is_jellyfish
            )
            if n_hull_nodes > 0
            else None
        )
        if n_hull_nodes > 0 and surf_weight > 0.0:
            f_surf, f_react, t_react = hull_surface_forces(
                pos, species, charge, hull_ions, hull_elecs, hull_center, surf_weight,
                wave_coords=wave_coords_nodes,
                wave_phase=phase,
                wavelength=wavelength,
                mod_depth=charge_mod_depth,
                pos_phase_shift=pos_phase_shift,
                nose_pos_suppress=nose_pos_suppress,
                is_jellyfish=is_jellyfish,
            )
            force += f_surf
            hull_force = f_react
            if lock_lateral_axis is not None:
                hull_force[lock_lateral_axis] = 0.0
            hull_torque = 0.0 if no_pitch else t_react

            # Обновление пассивного 2-модового резонатора реальными нормальными силами частиц
            if use_resonator and len(pos) > 0:
                f_on_nodes_res, _ = compute_hull_node_forces(
                    pos, species, charge, hull_ions, hull_elecs, surf_weight,
                    wave_coords=wave_coords_nodes, wave_phase=phase, wavelength=wavelength,
                    mod_depth=charge_mod_depth, pos_phase_shift=pos_phase_shift,
                    nose_pos_suppress=nose_pos_suppress, is_jellyfish=is_jellyfish,
                )
                f_nodes_loc = rotate_2d(f_on_nodes_res, -hull_angle)
                s_nd = np.clip(wave_coords_nodes, 0.0, 1.0)
                x_n_nd = 2.0 * s_nd - 1.0
                k_res = _wavelength_to_k(wavelength)
                if _is_peristaltic_mode(mode):
                    env_nd = np.maximum(0.0, 1.0 - x_n_nd ** 2)
                    side_nd = np.where(base_hull_local[:, 1] >= 0.0, 1.0, -1.0)
                    f_proj = f_nodes_loc[:, 1] * side_nd
                elif _mode_blend(mode) < 0.5:
                    env_nd = np.maximum(0.0, 1.0 - x_n_nd ** 2)
                    f_proj = f_nodes_loc[:, 1]
                elif _is_stingray_mode(mode):
                    env_nd = np.ones_like(s_nd) / np.sqrt(max(k_res / (2.0 * np.pi), 1.0))
                    f_proj = f_nodes_loc[:, 1]
                else:
                    env_nd = np.maximum(0.0, s_nd) ** 1.35
                    f_proj = f_nodes_loc[:, 1]

                Q1 = float(np.sum(f_proj * env_nd * np.cos(k_res * s_nd)))
                Q2 = float(np.sum(f_proj * env_nd * np.sin(k_res * s_nd)))
                a1 = (Q1 - 2.0 * res_zeta * res_m_eff * res_omega_0 * res_dq1 - res_m_eff * (res_omega_0 ** 2) * res_q1) / res_m_eff
                a2 = (Q2 - 2.0 * res_zeta * res_m_eff * res_omega_0 * res_dq2 - res_m_eff * (res_omega_0 ** 2) * res_q2) / res_m_eff
                res_dq1 += a1 * DT
                res_dq2 += a2 * DT
                res_q1 += res_dq1 * DT
                res_q2 += res_dq2 * DT
                q_mag_cur = float(np.hypot(res_q1, res_q2))
                if q_mag_cur > res_q_max:
                    sc_r = res_q_max / q_mag_cur
                    res_q1 *= sc_r; res_q2 *= sc_r; res_dq1 *= sc_r; res_dq2 *= sc_r

        # B -> A -> O -> A (интегратор BAOAB)
        if mag_active and len(pos) > 0:
            f_mir_1 = evaluate_magnetic_mirror_and_faraday_force(
                pos, vel, vel_z, mass, hull_center, hull_angle, phase, wavelength,
                hull_geom, mag_mode_key, b_strength_val, b_mod_depth_val,
                is_jellyfish=is_jellyfish,
                mode=mode, amplitude=float(amplitude), sharpness=float(sharpness),
            )
            force += f_mir_1
            f_mir_react_1 = -np.sum(f_mir_1, axis=0)
            if lock_lateral_axis is not None:
                f_mir_react_1[lock_lateral_axis] = 0.0
            hull_force = hull_force + f_mir_react_1
            if not no_pitch:
                r_m1 = minimum_image(pos - hull_center[None, :])
                hull_torque -= float(np.sum(r_m1[:, 0] * f_mir_1[:, 1] - r_m1[:, 1] * f_mir_1[:, 0]))
        vel += 0.5 * (force / mass[:, None]) * DT
        if mag_active and len(pos) > 0:
            b_part_1 = evaluate_magnetic_field(
                pos, hull_center, hull_angle, phase, wavelength, hull_geom,
                mag_mode_key, b_strength_val, b_mod_depth_val,
                is_jellyfish=is_jellyfish,
                mode=mode, amplitude=float(amplitude), sharpness=float(sharpness),
            )
            dv_b1 = boris_magnetic_rotation(vel, vel_z, charge, mass, b_part_1, 0.5 * DT)
            if (not is_wind_tunnel) and hull_mass > 1e-12:
                dp_p1 = mass[:, None] * dv_b1[:, :2]
                dp_h1 = -np.sum(dp_p1, axis=0)
                if lock_lateral_axis is not None:
                    dp_h1[lock_lateral_axis] = 0.0
                hull_vel = hull_vel + dp_h1 / hull_mass
                if not no_pitch:
                    r_b1 = minimum_image(pos - hull_center[None, :])
                    dL_h1 = -float(np.sum(r_b1[:, 0] * dp_p1[:, 1] - r_b1[:, 1] * dp_p1[:, 0]))
                    hull_omega = float(hull_omega + dL_h1 / max(hull_inertia, 1e-6))
        pos = pos + 0.5 * vel * DT
        _apply_medium_heat_source(
            vel, mass, medium_temp_val, damping_coeff, heat_rng, DT, flow_drift_vx=flow_vx
        )
        if mag_active and len(vel_z) > 0:
            gamma_z = MEDIUM_THERMAL_COUPLING + (float(damping_coeff) / np.maximum(mass, 1e-12))
            c_z = np.exp(-gamma_z * DT)
            if medium_temp_val > 0.0:
                sigma_z = np.sqrt(np.maximum(0.0, 1.0 - c_z * c_z))
                v_t_z = np.sqrt(medium_temp_val / np.maximum(mass, 1e-12))
                vel_z = c_z * vel_z + sigma_z * vz_rng.normal(0.0, 1.0, size=len(vel_z)) * v_t_z
            else:
                vel_z = c_z * vel_z
        pos = pos + 0.5 * vel * DT
                
        if len(pos) > 0:
            if is_wind_tunnel:
                wrapped_x = (pos[:, 0] < 0.0) | (pos[:, 0] >= BOX_X)
                if np.any(wrapped_x):
                    n_resp = int(np.sum(wrapped_x))
                    pos[wrapped_x, 0] = 0.02 if flow_vx >= 0.0 else (BOX_X - 0.02)
                    pos[wrapped_x, 1] = spawn_rng.uniform(0.05, BOX_Y - 0.05, size=n_resp)
                    v_th_new = spawn_rng.normal(0.0, 1.0, size=(n_resp, 2)) * _medium_target_v_rms(
                        medium_temp_val, mass[wrapped_x]
                    )
                    vel[wrapped_x, 0] = flow_vx + v_th_new[:, 0]
                    vel[wrapped_x, 1] = v_th_new[:, 1]
                    if mag_active:
                        vel_z[wrapped_x] = vz_rng.normal(0.0, 1.0, size=n_resp) * np.sqrt(
                            max(0.0, medium_temp_val) / np.maximum(mass[wrapped_x], 1e-12)
                        )
                    for k_idx in np.where(wrapped_x)[0]:
                        if k_idx < n_trails:
                            trails_buf[k_idx].clear()
            else:
                # Режим Free flight: гасим реактивную струю на границах до тепловой скорости
                wrapped_any = (
                    (pos[:, 0] < 0.0) | (pos[:, 0] >= BOX_X) |
                    (pos[:, 1] < 0.0) | (pos[:, 1] >= BOX_Y)
                )
                if np.any(wrapped_any):
                    n_resp = int(np.sum(wrapped_any))
                    v_th_new = spawn_rng.normal(0.0, 1.0, size=(n_resp, 2)) * _medium_target_v_rms(
                        medium_temp_val, mass[wrapped_any]
                    )
                    vel[wrapped_any] = v_th_new
                    if mag_active:
                        vel_z[wrapped_any] = vz_rng.normal(0.0, 1.0, size=n_resp) * np.sqrt(
                            max(0.0, medium_temp_val) / np.maximum(mass[wrapped_any], 1e-12)
                        )
                    for k_idx in np.where(wrapped_any)[0]:
                        if k_idx < n_trails:
                            trails_buf[k_idx].clear()

        pos %= np.array([BOX_X, BOX_Y])


        


        


        
        # Перемещение корпуса и переиспользование локальной геометрии без повторного вызова make_hull_nodes
        if is_wind_tunnel:
            hull_vel = np.zeros(2, dtype=float)
            hull_omega = 0.0
            if no_pitch:
                hull_angle = 0.0
        elif hull_mass > 1e-12:
            hull_vel += 0.5 * (hull_force / hull_mass) * DT
            if lock_lateral_axis is not None:
                hull_vel[lock_lateral_axis] = 0.0
            hull_center = (hull_center + hull_vel * DT) % np.array([BOX_X, BOX_Y])
            if lock_lateral_axis is not None:
                hull_center[lock_lateral_axis] = init_x if lock_lateral_axis == 0 else init_y
            if no_pitch:
                hull_omega = 0.0
                hull_angle = 0.0
            else:
                hull_omega += 0.5 * (hull_torque / hull_inertia) * DT
                hull_angle += hull_omega * DT

            if n_hull_nodes > 0:
                hull_pos = hull_center[None, :] + rotate_2d(base_hull_local, hull_angle)
                hull_ions = hull_center[None, :] + rotate_2d(base_ions_local, hull_angle)
                hull_elecs = hull_center[None, :] + rotate_2d(base_elecs_local, hull_angle)
            geom_hull_pos = hull_center[None, :] + rotate_2d(curr_geom_local, hull_angle)
            hull_deform_vel = rotate_2d(v_deform_local, hull_angle)

        hull_vel, hull_omega = enforce_exterior_hull_clearance(
            pos=pos,
            vel=vel,
            mass=mass,
            hull_pos=geom_hull_pos,
            hull_center=hull_center,
            hull_vel=hull_vel,
            hull_omega=hull_omega,
            hull_mass=hull_mass,
            hull_inertia=hull_inertia,
            hull_deform_vel=hull_deform_vel,
            clearance=EXTERIOR_PARTICLE_CLEARANCE,
            update_hull_momentum=(not is_wind_tunnel),
            disable_pitch_rotation=no_pitch,
            lock_lateral_axis=lock_lateral_axis,
        )
        if is_wind_tunnel:
            hull_vel = np.zeros(2, dtype=float)
            hull_omega = 0.0
        if no_pitch:
            hull_angle = 0.0
            hull_omega = 0.0
            if lock_lateral_axis is not None:
                hull_vel[lock_lateral_axis] = 0.0

        # Вторая половина шага сил (используем уже повёрнутые hull_ions / hull_elecs)
        force2 = pairwise_medium_forces(pos, charge, species)
        hull_force2 = np.zeros(2, dtype=float)
        hull_torque2 = 0.0
        if n_hull_nodes > 0 and surf_weight > 0.0:
            f_surf2, f_react2, t_react2 = hull_surface_forces(
                pos, species, charge, hull_ions, hull_elecs, hull_center, surf_weight,
                wave_coords=wave_coords_nodes,
                wave_phase=phase,
                wavelength=wavelength,
                mod_depth=charge_mod_depth,
                pos_phase_shift=pos_phase_shift,
                nose_pos_suppress=nose_pos_suppress,
                is_jellyfish=is_jellyfish,
            )
            force2 += f_surf2
            hull_force2 = f_react2
            if lock_lateral_axis is not None:
                hull_force2[lock_lateral_axis] = 0.0
            hull_torque2 = 0.0 if no_pitch else t_react2

        if mag_active and len(pos) > 0:
            b_part_2 = evaluate_magnetic_field(
                pos, hull_center, hull_angle, phase, wavelength, hull_geom,
                mag_mode_key, b_strength_val, b_mod_depth_val,
                is_jellyfish=is_jellyfish,
                mode=mode, amplitude=float(amplitude), sharpness=float(sharpness),
            )
            dv_b2 = boris_magnetic_rotation(vel, vel_z, charge, mass, b_part_2, 0.5 * DT)
            if (not is_wind_tunnel) and hull_mass > 1e-12:
                dp_p2 = mass[:, None] * dv_b2[:, :2]
                dp_h2 = -np.sum(dp_p2, axis=0)
                if lock_lateral_axis is not None:
                    dp_h2[lock_lateral_axis] = 0.0
                hull_vel = hull_vel + dp_h2 / hull_mass
                if not no_pitch:
                    r_b2 = minimum_image(pos - hull_center[None, :])
                    dL_h2 = -float(np.sum(r_b2[:, 0] * dp_p2[:, 1] - r_b2[:, 1] * dp_p2[:, 0]))
                    hull_omega = float(hull_omega + dL_h2 / max(hull_inertia, 1e-6))
        if mag_active and len(pos) > 0:
            f_mir_2 = evaluate_magnetic_mirror_and_faraday_force(
                pos, vel, vel_z, mass, hull_center, hull_angle, phase, wavelength,
                hull_geom, mag_mode_key, b_strength_val, b_mod_depth_val,
                is_jellyfish=is_jellyfish,
                mode=mode, amplitude=float(amplitude), sharpness=float(sharpness),
            )
            force2 += f_mir_2
            f_mir_react_2 = -np.sum(f_mir_2, axis=0)
            if lock_lateral_axis is not None:
                f_mir_react_2[lock_lateral_axis] = 0.0
            hull_force2 = hull_force2 + f_mir_react_2
            if not no_pitch:
                r_m2 = minimum_image(pos - hull_center[None, :])
                hull_torque2 -= float(np.sum(r_m2[:, 0] * f_mir_2[:, 1] - r_m2[:, 1] * f_mir_2[:, 0]))
        vel += 0.5 * (force2 / mass[:, None]) * DT

        if is_wind_tunnel:
            hull_vel = np.zeros(2, dtype=float)
            hull_omega = 0.0
        elif hull_mass > 1e-12:
            hull_vel += 0.5 * (hull_force2 / hull_mass) * DT
            if lock_lateral_axis is not None:
                hull_vel[lock_lateral_axis] = 0.0
            if no_pitch:
                hull_omega = 0.0
                hull_angle = 0.0
            else:
                internal_world = evaluate_internal_particles_world(
                    internal_norm, mode, phase, float(amplitude), hull_center, hull_angle, len_scale,
                    sharpness=float(sharpness), wavelength=wavelength, geom=hull_geom,
                )
                hull_inertia2 = _compute_hull_moment_of_inertia(
                    geom_hull_pos, hull_center, shell_mass, internal_world, internal_mass
                )
                hull_omega += 0.5 * (hull_torque2 / hull_inertia2) * DT

        if use_lbm_cfd:
            curr_hull_cfd = geom_hull_pos % np.array([BOX_X, BOX_Y])
            solid_step = _cfd_solid_mask(curr_hull_cfd, hull_center)
            wall_ux, wall_uy = _cfd_wall_velocity_field(
                solid_step, prev_hull_cfd, curr_hull_cfd, prev_center_cfd, hull_center, DT
            )
            cfd_f = _cfd_step(
                cfd_f, solid_step, cfd_tau, wall_ux, wall_uy, p_damping=0.10, flow_vx_world=flow_vx
            )
            prev_hull_cfd = curr_hull_cfd
            prev_center_cfd = hull_center.copy()

        if step % SUBSTEPS_PER_FRAME == 0:
            hull_vel, hull_omega = enforce_exterior_hull_clearance(
                pos=pos,
                vel=vel,
                mass=mass,
                hull_pos=geom_hull_pos,
                hull_center=hull_center,
                hull_vel=hull_vel,
                hull_omega=hull_omega,
                hull_mass=hull_mass,
                hull_inertia=hull_inertia,
                hull_deform_vel=hull_deform_vel,
                clearance=EXTERIOR_PARTICLE_CLEARANCE,
                update_hull_momentum=(not is_wind_tunnel),
                disable_pitch_rotation=no_pitch,
                lock_lateral_axis=lock_lateral_axis,
            )
            if is_wind_tunnel:
                hull_vel = np.zeros(2, dtype=float)
                hull_omega = 0.0
            if no_pitch:
                hull_angle = 0.0
                hull_omega = 0.0
                if lock_lateral_axis is not None:
                    hull_vel[lock_lateral_axis] = 0.0

            internal_world = evaluate_internal_particles_world(
                internal_norm, mode, phase, float(amplitude), hull_center, hull_angle, len_scale,
                sharpness=float(sharpness), wavelength=wavelength, geom=hull_geom,
            )

            for k in range(n_trails):
                if len(trails_buf[k]) > 0:
                    if np.hypot(pos[k, 0] - trails_buf[k][-1][0], pos[k, 1] - trails_buf[k][-1][1]) > 0.5 * BOX_Y:
                        trails_buf[k].clear()
                trails_buf[k].append(pos[k].copy())
                if len(trails_buf[k]) > TRAIL_LEN:
                    trails_buf[k].pop(0)

            hull_ion_q, hull_elec_q = _compute_hull_ion_charge_weights(
                n_hull_nodes,
                surf_weight,
                wave_coords=wave_coords_nodes,
                wave_phase=phase,
                wavelength=wavelength,
                mod_depth=charge_mod_depth,
                pos_phase_shift=pos_phase_shift,
                nose_pos_suppress=nose_pos_suppress,
                is_jellyfish=is_jellyfish,
            )

            phi_frame = None
            solid_phi = None
            if show_dynamic_field:
                solid_phi = _phi_solid_mask(geom_hull_pos % np.array([BOX_X, BOX_Y]), hull_center)
                phi_frame = compute_electric_potential_grid(
                    _PHI_PTS,
                    (PHI_NY, PHI_NX),
                    hull_ions,
                    hull_elecs,
                    hull_ion_q,
                    hull_elec_q,
                    pos,
                    charge,
                    solid_phi,
                    softening=COULOMB_SOFTENING,
                )

            b_vec_frame = None
            b_mag_frame = None
            if bool(show_mag_field) and mag_active:
                if solid_phi is None:
                    solid_phi = _phi_solid_mask(geom_hull_pos % np.array([BOX_X, BOX_Y]), hull_center)
                b_grid = evaluate_magnetic_field(
                    _PHI_PTS, hull_center, hull_angle, phase, wavelength, hull_geom,
                    mag_mode_key, b_strength_val, b_mod_depth_val,
                    is_jellyfish=is_jellyfish,
                    mode=mode, amplitude=float(amplitude), sharpness=float(sharpness),
                ).reshape(PHI_NY, PHI_NX, 3)
                b_grid[solid_phi] = np.nan
                b_vec_frame = b_grid[..., :2].astype(np.float32)
                if mag_mode_key == "magnetosonic":
                    b_mag_frame = b_grid[..., 2].astype(np.float32)
                else:
                    b_mag_frame = np.linalg.norm(b_grid, axis=2).astype(np.float32)

            field_frame, vmin_f, vmax_f = None, 0.0, 1.0
            if cfd_enabled:
                solid_i = _cfd_solid_mask(geom_hull_pos % np.array([BOX_X, BOX_Y]), hull_center)
                if is_ion_flow_mode:
                    if n_hull_nodes > 0:
                        if prev_hull_ions_frame is not None and len(prev_hull_ions_frame) == len(hull_ions):
                            hull_ions_v = minimum_image(hull_ions - prev_hull_ions_frame) / max(DT, 1e-12)
                        else:
                            hull_ions_v = np.broadcast_to(hull_vel, hull_ions.shape)
                    else:
                        hull_ions_v = np.zeros((0, 2))

                    field_frame, vmin_f, vmax_f = _compute_real_ion_flow_field(
                        pos, vel, hull_ions, hull_ions_v, hull_ion_q, solid_i, glow_gain=glow_gain_val
                    )
                elif is_ion_cocoon_mode:
                    field_frame, vmin_f, vmax_f = _compute_ion_cocoon_field(
                        pos, vel, geom_hull_pos, hull_ions, hull_elecs,
                        hull_ion_q, hull_elec_q, charge, solid_i, glow_gain=glow_gain_val,
                    )
                elif is_ion_waves_mode:
                    field_frame, vmin_f, vmax_f = _compute_ion_waves_field(
                        pos, cfd_f, solid_i, glow_gain=glow_gain_val
                    )
                else:
                    field_frame, vmin_f, vmax_f = _cfd_render_field(
                        cfd_f, solid_i, cfd_vis_mode, glow_gain=glow_gain_val
                    )

            prev_hull_ions_frame = hull_ions.copy() if n_hull_nodes > 0 else None

            trajectory.append({
                "phase": phase,
                "modal_q": (res_q1, res_q2) if use_resonator else None,
                "res_amp": float(np.hypot(res_q1, res_q2)) if use_resonator else 0.0,
                "hull_center": hull_center.copy(),
                "hull_angle": 0.0 if no_pitch else float(hull_angle),
                "hull_pos": (geom_hull_pos % np.array([BOX_X, BOX_Y])).copy(),
                "hull_ions": (hull_ions % np.array([BOX_X, BOX_Y])).copy(),
                "hull_elecs": (hull_elecs % np.array([BOX_X, BOX_Y])).copy(),
                "ion_q": hull_ion_q.copy(),
                "elec_q": hull_elec_q.copy(),
                "internal": (internal_world % np.array([BOX_X, BOX_Y])).copy(),
                "pos": pos.copy(),
                "trails": [np.array(tr) for tr in trails_buf],
                "phi": phi_frame,
                "B_vec": b_vec_frame,
                "B_mag": b_mag_frame,
                "field": field_frame,
                "vmin": vmin_f,
                "vmax": vmax_f,
            })

    return trajectory



# ============================================================
# PART 3B: 2D COMPRESSIBLE RESISTIVE MHD (RECONNECTION & PLASMOIDS)
# ============================================================

MHD_GAMMA = 5.0 / 3.0
MHD_NX, MHD_NY = 80, 45  # 16:9 grid matching main domain aspect ratio

MHD_ENV_PRESETS = {
    "MPD-сопло (10¹⁴ см⁻³, 50 мТл)": {
        "rho0": 1.0, "p0": 0.15, "b0": 0.90,
        "n_cm3": 1e14, "b_si": 5e-2, "L_m": 0.5, "d_i_m": 2.28e-2,
    },
    "Геликон / инжекция (10¹² см⁻³, 5 мТл)": {
        "rho0": 1.0, "p0": 0.40, "b0": 0.65,
        "n_cm3": 1e12, "b_si": 5e-3, "L_m": 2.0, "d_i_m": 0.228,
    },
    "Ионосфера Земли (10⁶ см⁻³, 30 мкТл)": {
        "rho0": 0.6, "p0": 0.30, "b0": 0.45,
        "n_cm3": 1e6, "b_si": 3e-5, "L_m": 500.0, "d_i_m": 228.0,
    },
    "LISM / LIC (0.3 см⁻³, 0.3 нТл)": {
        "rho0": 0.3, "p0": 0.90, "b0": 0.22,
        "n_cm3": 0.3, "b_si": 3e-10, "L_m": 500.0, "d_i_m": 4.16e5,
    },
}
DEFAULT_MHD_ENV = "MPD-сопло (10¹⁴ см⁻³, 50 мТл)"

MHD_RECONN_CMAP = LinearSegmentedColormap.from_list(
    "mhd_reconnection_jz",
    [
        (0.00, "#02040a"),
        (0.18, "#0f172a"),
        (0.38, "#1d4ed8"),
        (0.58, "#06b6d4"),
        (0.76, "#e879f9"),
        (0.90, "#fde047"),
        (1.00, "#ffffff"),
    ],
    N=256,
)
MHD_RECONN_CMAP.set_bad(color="#02040a")


def _mhd_mode_key(mode: str) -> str:
    if _mode_blend(mode) < 0.5:
        return "jellyfish"
    if _is_peristaltic_mode(mode):
        return "peristaltic"
    if _is_stingray_mode(mode):
        return "stingray"
    return "fish"


def _mhd_fast_speed(rho, p, bx, by, bn):
    cs2 = np.maximum(MHD_GAMMA * p / np.maximum(rho, 1e-8), 1e-8)
    va2 = (bx * bx + by * by) / np.maximum(rho, 1e-8)
    van2 = (bn * bn) / np.maximum(rho, 1e-8)
    s = cs2 + va2
    disc = np.maximum(0.0, s * s - 4.0 * cs2 * van2)
    return np.sqrt(0.5 * (s + np.sqrt(disc)))


def _mhd_prim_to_cons(rho, vx, vy, p, bx, by):
    et = p / (MHD_GAMMA - 1.0) + 0.5 * rho * (vx * vx + vy * vy) + 0.5 * (bx * bx + by * by)
    return np.stack([rho, rho * vx, rho * vy, et, bx, by], axis=0)


def _mhd_cons_to_prim(U, rho_floor=1e-4, p_floor=1e-4):
    rho = np.maximum(U[0], rho_floor)
    vx = U[1] / rho
    vy = U[2] / rho
    bx = U[4]
    by = U[5]
    p = np.maximum((U[3] - 0.5 * rho * (vx * vx + vy * vy) - 0.5 * (bx * bx + by * by)) * (MHD_GAMMA - 1.0), p_floor)
    return rho, vx, vy, p, bx, by


def _mhd_flux_x(U):
    rho, vx, vy, p, bx, by = _mhd_cons_to_prim(U)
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


def _mhd_flux_y(U):
    rho, vx, vy, p, bx, by = _mhd_cons_to_prim(U)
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


def _mhd_rusanov_step(U, dx, dy, dt, periodic: bool = False):
    pad_mode = "wrap" if periodic else "edge"
    Ux_pad = np.pad(U, ((0, 0), (1, 1), (0, 0)), mode=pad_mode)
    Fx_pad = _mhd_flux_x(Ux_pad)
    rho_p, vx_p, vy_p, p_p, bx_p, by_p = _mhd_cons_to_prim(Ux_pad)
    cfx = np.abs(vx_p) + _mhd_fast_speed(rho_p, p_p, bx_p, by_p, bx_p)
    amax_x = np.maximum(cfx[:-1, :], cfx[1:, :])
    Fx = 0.5 * (Fx_pad[:, :-1, :] + Fx_pad[:, 1:, :]) - 0.5 * amax_x[None] * (Ux_pad[:, 1:, :] - Ux_pad[:, :-1, :])

    Uy_pad = np.pad(U, ((0, 0), (0, 0), (1, 1)), mode=pad_mode)
    Fy_pad = _mhd_flux_y(Uy_pad)
    rho_p, vx_p, vy_p, p_p, bx_p, by_p = _mhd_cons_to_prim(Uy_pad)
    cfy = np.abs(vy_p) + _mhd_fast_speed(rho_p, p_p, bx_p, by_p, by_p)
    amax_y = np.maximum(cfy[:, :-1], cfy[:, 1:])
    Fy = 0.5 * (Fy_pad[:, :, :-1] + Fy_pad[:, :, 1:]) - 0.5 * amax_y[None] * (Uy_pad[:, :, 1:] - Uy_pad[:, :, :-1])

    return U - (dt / dx) * (Fx[:, 1:, :] - Fx[:, :-1, :]) - (dt / dy) * (Fy[:, :, 1:] - Fy[:, :, :-1])


def _mhd_resistive_and_clean(U, psi, dx, dy, dt, eta, ch, periodic: bool = False):
    pad_mode = "wrap" if periodic else "edge"
    bx, by = U[4], U[5]
    bx_p = np.pad(bx, 1, mode=pad_mode)
    by_p = np.pad(by, 1, mode=pad_mode)
    jz = (by_p[2:, 1:-1] - by_p[:-2, 1:-1]) / (2.0 * dx) - (bx_p[1:-1, 2:] - bx_p[1:-1, :-2]) / (2.0 * dy)
    if eta > 0.0:
        lap_bx = (bx_p[2:, 1:-1] - 2.0 * bx + bx_p[:-2, 1:-1]) / (dx * dx) + (bx_p[1:-1, 2:] - 2.0 * bx + bx_p[1:-1, :-2]) / (dy * dy)
        lap_by = (by_p[2:, 1:-1] - 2.0 * by + by_p[:-2, 1:-1]) / (dx * dx) + (by_p[1:-1, 2:] - 2.0 * by + by_p[1:-1, :-2]) / (dy * dy)
        dbx = dt * eta * lap_bx
        dby = dt * eta * lap_by
        # Exact midpoint magnetic-energy balance so internal energy increases strictly by dt * eta * jz^2
        U[4] += dbx
        U[5] += dby
        U[3] += dt * eta * (jz * jz) + (bx * dbx + by * dby) + 0.5 * (dbx * dbx + dby * dby)

    divB = (bx_p[2:, 1:-1] - bx_p[:-2, 1:-1]) / (2.0 * dx) + (by_p[1:-1, 2:] - by_p[1:-1, :-2]) / (2.0 * dy)
    psi_p = np.pad(psi, 1, mode=pad_mode)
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


def _interp_trajectory_state(trajectory, frac_idx: float):
    """Linearly interpolates ship center (MIC-safe), angle, and wave phase from `trajectory`."""
    n = len(trajectory)
    if n == 0:
        return np.array([HULL_INIT_X, HULL_INIT_Y], dtype=float), 0.0, 0.0
    if n == 1 or frac_idx <= 0.0:
        st0 = trajectory[0]
        return np.asarray(st0["hull_center"], dtype=float), float(st0["hull_angle"]), float(st0["phase"])
    if frac_idx >= n - 1:
        st1 = trajectory[-1]
        return np.asarray(st1["hull_center"], dtype=float), float(st1["hull_angle"]), float(st1["phase"])

    i0 = int(np.floor(frac_idx))
    i1 = min(i0 + 1, n - 1)
    a = frac_idx - i0
    c0 = np.asarray(trajectory[i0]["hull_center"], dtype=float)
    c1 = np.asarray(trajectory[i1]["hull_center"], dtype=float)
    dc = minimum_image(c1 - c0)
    center = (c0 + a * dc) % np.array([BOX_X, BOX_Y])

    ang0 = float(trajectory[i0]["hull_angle"])
    ang1 = float(trajectory[i1]["hull_angle"])
    dang = (ang1 - ang0 + np.pi) % (2.0 * np.pi) - np.pi
    angle = ang0 + a * dang

    ph0 = float(trajectory[i0]["phase"])
    ph1 = float(trajectory[i1]["phase"])
    phase = ph0 + a * (ph1 - ph0)
    return center, angle, phase


def run_mhd_2d_resistive(
    mode: str,
    env_name: str = DEFAULT_MHD_ENV,
    eta: float = 0.025,
    amp_b: float = 1.5,
    amp_f: float = 0.8,
    n_frames: int = 80,
    v_inflow: float = 0.25,
    nx: int = MHD_NX,
    ny: int = MHD_NY,
    return_frames: bool = True,
    trajectory: list = None,
    hull_geom: dict = None,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    is_wind_tunnel: bool = False,
):
    """
    Runs a 2D compressible resistive MHD simulation on the exact world domain
    [0, BOX_X] x [0, BOX_Y]. When `trajectory` is provided, the forcing region
    tracks the ship's live center, pitch angle, size, and wave phase in real time.
    Magnetic driving is derived from a vector potential A_z so div(B) is preserved.
    """
    preset = MHD_ENV_PRESETS.get(env_name, MHD_ENV_PRESETS[DEFAULT_MHD_ENV])
    rho0, p0, b0 = float(preset["rho0"]), float(preset["p0"]), float(preset["b0"])
    beta = p0 / max(0.5 * b0 * b0, 1e-12)
    di_over_L = float(preset["d_i_m"]) / max(float(preset["L_m"]), 1e-12)
    mode_key = _mhd_mode_key(mode)
    g = hull_geom if hull_geom is not None else get_hull_geom(False)
    half_L = max(float(g.get("half_len", HULL_HALF_LEN)), 0.1)
    r_max = max(float(g.get("r_max", HULL_R_MAX)), 0.05)

    has_traj = (trajectory is not None) and (len(trajectory) > 0)
    periodic = (not is_wind_tunnel) if has_traj else False
    eff_v_inflow = float(v_inflow) if is_wind_tunnel or (not has_traj) else 0.0
    pad_mode = "wrap" if periodic else "edge"

    x_min, x_max = 0.0, BOX_X
    y_min, y_max = 0.0, BOX_Y
    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny
    xs = x_min + (np.arange(nx) + 0.5) * dx
    ys = y_min + (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    rho = np.full((nx, ny), rho0)
    vx = np.full((nx, ny), eff_v_inflow)
    vy = np.zeros((nx, ny))
    p = np.full((nx, ny), p0)
    bx = np.full((nx, ny), b0)
    by = np.zeros((nx, ny))
    U = _mhd_prim_to_cons(rho, vx, vy, p, bx, by)
    psi = np.zeros((nx, ny))

    n_out = max(1, int(n_frames))
    if has_traj:
        n_out = len(trajectory)
        t_end = 3.6 * (n_out / 80.0)
        t_end = float(np.clip(t_end, 1.5, 12.0))
    else:
        t_end = 3.6
    dt_frame = t_end / n_out
    t = 0.0
    next_frame_t = 0.0
    frames = []
    f_tot_log, f_gas_log, f_mag_log = [], [], []
    jz_peak_log = []
    divb_peak_log = []
    t_avg_start = min(1.2, 0.33 * t_end)
    eta_val = max(0.0, float(eta))
    amp_b_val = max(0.0, float(amp_b))
    amp_f_val = max(0.0, float(amp_f))

    omega_fallback = 2.0 * np.pi * 1.15
    k_spatial = _wavelength_to_k(wavelength)
    k_world = k_spatial / max(2.0 * half_L, 0.2)
    sig_y_hull = max(r_max * 1.35, 0.16)
    sig_x_hull = max(half_L * 0.96, 0.35)
    ctrl_hx = min(half_L * 1.35, 0.44 * BOX_X)
    ctrl_hy = min(max(r_max * 3.8, 0.72), 0.44 * BOX_Y)

    def _local_ship_coords(center_xy, angle_rad):
        d_x = X - float(center_xy[0])
        d_y = Y - float(center_xy[1])
        if periodic:
            d_x -= BOX_X * np.round(d_x / BOX_X)
            d_y -= BOX_Y * np.round(d_y / BOX_Y)
        c = np.cos(-float(angle_rad))
        s = np.sin(-float(angle_rad))
        x_loc = d_x * c - d_y * s
        y_loc = d_x * s + d_y * c
        return x_loc, y_loc

    def _build_env(x_loc, y_loc):
        if mode_key == "jellyfish":
            env_f = np.exp(-((x_loc / max(r_max * 1.15, 0.18)) ** 2)) * np.exp(-((y_loc / max(half_L * 0.85, 0.32)) ** 4))
            s_y = np.abs(y_loc) / max(half_L * 0.9, 0.35)
        elif mode_key == "fish":
            s_x = np.clip((x_loc + half_L) / max(2.0 * half_L, 0.2), 0.0, 1.0)
            env_f = np.exp(-((y_loc / sig_y_hull) ** 2)) * (0.25 + 0.75 * s_x ** 1.3) * np.exp(-((x_loc / sig_x_hull) ** 4))
            s_y = y_loc / sig_y_hull
        elif mode_key == "stingray":
            env_f = np.exp(-((y_loc / sig_y_hull) ** 2)) * np.exp(-((x_loc / sig_x_hull) ** 4))
            s_y = y_loc / sig_y_hull
        else:  # peristaltic
            env_f = np.exp(-((y_loc / max(sig_y_hull * 1.1, 0.18)) ** 2)) * np.exp(-((x_loc / sig_x_hull) ** 4))
            s_y = y_loc / max(sig_y_hull * 1.1, 0.18)
        return env_f, s_y

    while t < t_end - 1e-9:
        rho, vx, vy, p, bx, by = _mhd_cons_to_prim(U)
        cfx = np.abs(vx) + _mhd_fast_speed(rho, p, bx, by, bx)
        cfy = np.abs(vy) + _mhd_fast_speed(rho, p, bx, by, by)
        ch = float(max(np.max(cfx), np.max(cfy), 1e-3))
        dt_hyp = 0.28 * min(dx, dy) / ch
        dt_res = (0.20 * min(dx, dy) ** 2 / eta_val) if eta_val > 0.0 else 1e9
        dt = min(dt_hyp, dt_res, t_end - t)
        if return_frames and len(frames) < n_out:
            dt = min(dt, max(1e-5, next_frame_t - t)) if t < next_frame_t else dt
        if dt <= 1e-7:
            break

        if has_traj:
            frac_idx = (t / max(t_end, 1e-9)) * max(n_out - 1, 0)
            hull_c, hull_ang, phase = _interp_trajectory_state(trajectory, frac_idx)
        else:
            hull_c = np.array([HULL_INIT_X, HULL_INIT_Y], dtype=float)
            hull_ang = 0.0
            phase = omega_fallback * t

        x_loc, y_loc = _local_ship_coords(hull_c, hull_ang)
        env, s_y = _build_env(x_loc, y_loc)

        # Driving forces (local ship frame) and divergence-free vector potential dA_z
        if mode_key == "jellyfish":
            pulse = np.clip(np.sin(phase), 0.0, 1.0) ** 2
            fx_loc = amp_f_val * env * (0.25 + 0.75 * pulse)
            fy_loc = -0.35 * amp_f_val * env * np.sign(y_loc) * s_y * np.sin(phase)
            az_drv = amp_b_val * sig_y_hull * env * (0.55 * pulse + 0.25 * np.sin(phase)) * np.tanh(y_loc / max(sig_y_hull, 0.14))
        elif mode_key in ("fish", "stingray"):
            trav = np.sin(phase - k_world * (x_loc + half_L))
            plug = np.clip(trav, 0.0, 1.0) ** 2
            fx_loc = amp_f_val * env * plug
            fy_loc = 0.65 * amp_f_val * env * trav
            az_drv = amp_b_val * max(half_L * 0.22, 0.16) * env * trav
        else:  # peristaltic
            trav = np.sin(phase - k_world * (x_loc + half_L))
            plug = np.clip(trav, 0.0, 1.0) ** 2
            fx_loc = amp_f_val * env * plug
            fy_loc = -0.45 * amp_f_val * env * np.tanh(y_loc / max(sig_y_hull, 0.14)) * trav
            az_drv = amp_b_val * max(half_L * 0.22, 0.16) * env * plug * np.tanh(y_loc / max(sig_y_hull, 0.14))

        # Rotate forcing vector from ship frame to world frame
        ca, sa = np.cos(hull_ang), np.sin(hull_ang)
        fx_drv = fx_loc * ca - fy_loc * sa
        fy_drv = fx_loc * sa + fy_loc * ca

        # Divergence-free dB = curl(dA_z z_hat) = (dA_z/dy, -dA_z/dx)
        az_p = np.pad(az_drv, 1, mode=pad_mode)
        dbx_drv = (az_p[1:-1, 2:] - az_p[1:-1, :-2]) / (2.0 * dy)
        dby_drv = -(az_p[2:, 1:-1] - az_p[:-2, 1:-1]) / (2.0 * dx)

        U = _mhd_rusanov_step(U, dx, dy, dt, periodic=periodic)
        U, psi, jz = _mhd_resistive_and_clean(U, psi, dx, dy, dt, eta_val, ch, periodic=periodic)

        # Momentum forcing with exact kinetic energy increment
        rho_f, vx_f, vy_f, _, bx_f, by_f = _mhd_cons_to_prim(U, rho_floor=0.05 * rho0, p_floor=0.05 * p0)
        dpx = dt * fx_drv
        dpy = dt * fy_drv
        U[1] += dpx
        U[2] += dpy
        U[3] += (vx_f * dpx + vy_f * dpy) + 0.5 * (dpx * dpx + dpy * dpy) / rho_f

        # Magnetic driving with exact midpoint magnetic-energy balance (prevents artificial cooling)
        rate_b = dt * 1.5
        dbx = rate_b * dbx_drv
        dby = rate_b * dby_drv
        U[4] += dbx
        U[5] += dby
        U[3] += (bx_f * dbx + by_f * dby) + 0.5 * (dbx * dbx + dby * dby)

        if not periodic:
            U[0, 0, :] = rho0
            U[1, 0, :] = rho0 * eff_v_inflow
            U[2, 0, :] = 0.0
            U[4, 0, :] = b0
            U[5, 0, :] = 0.0
            U[3, 0, :] = p0 / (MHD_GAMMA - 1.0) + 0.5 * rho0 * eff_v_inflow ** 2 + 0.5 * b0 ** 2

        rho_c, vx_c, vy_c, p_c, bx_c, by_c = _mhd_cons_to_prim(U, rho_floor=0.05 * rho0, p_floor=0.05 * p0)
        U = _mhd_prim_to_cons(rho_c, vx_c, vy_c, p_c, bx_c, by_c)
        t += dt

        # Moving control box centered on the ship (wrapped periodically if needed)
        cx_i = int(round((hull_c[0] - x_min) / dx)) % nx
        cy_j = int(round((hull_c[1] - y_min) / dy)) % ny
        hx_c = max(2, min(int(round(ctrl_hx / dx)), nx // 2 - 2))
        hy_c = max(2, min(int(round(ctrl_hy / dy)), ny // 2 - 2))

        if periodic:
            i_left = (cx_i - hx_c) % nx
            i_right = (cx_i + hx_c) % nx
            j_bot = (cy_j - hy_c) % ny
            j_top = (cy_j + hy_c) % ny
            j_slice = (np.arange(cy_j - hy_c, cy_j + hy_c + 1) % ny)
            i_slice = (np.arange(cx_i - hx_c, cx_i + hx_c + 1) % nx)
        else:
            i_left = max(1, cx_i - hx_c)
            i_right = min(nx - 2, cx_i + hx_c)
            j_bot = max(1, cy_j - hy_c)
            j_top = min(ny - 2, cy_j + hy_c)
            j_slice = np.arange(j_bot, j_top + 1)
            i_slice = np.arange(i_left, i_right + 1)

        def _fx_gas(ix):
            return np.sum(rho_c[ix, j_slice] * vx_c[ix, j_slice] ** 2 + p_c[ix, j_slice]) * dy

        def _fx_mag(ix):
            return np.sum(0.5 * (by_c[ix, j_slice] ** 2 - bx_c[ix, j_slice] ** 2)) * dy

        def _fy_gas(jy):
            return np.sum(rho_c[i_slice, jy] * vx_c[i_slice, jy] * vy_c[i_slice, jy]) * dx

        def _fy_mag(jy):
            return np.sum(-bx_c[i_slice, jy] * by_c[i_slice, jy]) * dx

        fg = float(-(_fx_gas(i_right) - _fx_gas(i_left) + _fy_gas(j_top) - _fy_gas(j_bot)))
        fm = float(-(_fx_mag(i_right) - _fx_mag(i_left) + _fy_mag(j_top) - _fy_mag(j_bot)))
        ft = fg + fm
        if t >= t_avg_start:
            f_gas_log.append(fg)
            f_mag_log.append(fm)
            f_tot_log.append(ft)
            jz_peak_log.append(float(np.max(np.abs(jz))))
            bx_pp = np.pad(bx_c, 1, mode=pad_mode)
            by_pp = np.pad(by_c, 1, mode=pad_mode)
            divb_cur = (bx_pp[2:, 1:-1] - bx_pp[:-2, 1:-1]) / (2.0 * dx) + (by_pp[1:-1, 2:] - by_pp[1:-1, :-2]) / (2.0 * dy)
            divb_peak_log.append(float(np.max(np.abs(divb_cur))))

        if return_frames and len(frames) < n_out and t >= next_frame_t - 1e-9:
            frames.append({
                "jz": np.abs(jz).T.astype(np.float32),      # (ny, nx) for imshow
                "bx": bx_c.T.astype(np.float32),
                "by": by_c.T.astype(np.float32),
                "rho": rho_c.T.astype(np.float32),
                "f_tot": ft,
                "f_gas": fg,
                "f_mag": fm,
                "t": t,
            })
            next_frame_t += dt_frame

    if return_frames:
        while len(frames) < n_out and frames:
            frames.append(frames[-1])

    stats = {
        "env_name": env_name,
        "mode": mode_key,
        "beta": beta,
        "di_over_L": di_over_L,
        "valid_label": "МГД применима" if di_over_L < 0.2 else ("Пограничный режим" if di_over_L < 1.0 else "НЕ МГД (кинетика)"),
        "eta": eta_val,
        "f_tot": float(np.mean(f_tot_log)) if f_tot_log else 0.0,
        "f_gas": float(np.mean(f_gas_log)) if f_gas_log else 0.0,
        "f_mag": float(np.mean(f_mag_log)) if f_mag_log else 0.0,
        "jz_peak": float(np.mean(jz_peak_log)) if jz_peak_log else 0.0,
        "divb_peak": float(np.mean(divb_peak_log)) if divb_peak_log else 0.0,
        "eta_num_est": float(0.5 * 1.0 * dx),
    }
    return frames, stats


def compare_mhd_reconnection(
    mode: str,
    env_name: str,
    eta: float,
    amp_b: float,
    amp_f: float,
    s_res_cached: dict = None,
    trajectory: list = None,
    hull_geom: dict = None,
    wavelength: float = DEFAULT_WAVELENGTH_HULL,
    is_wind_tunnel: bool = False,
    v_inflow: float = 0.25,
) -> str:
    """Runs paired ideal (eta=0) vs resistive (eta>0) 2D MHD comparison (reusing `s_res_cached` if given)."""
    eta_val = max(0.005, float(eta))
    _, s_ideal = run_mhd_2d_resistive(
        mode, env_name, eta=0.0, amp_b=amp_b, amp_f=amp_f,
        v_inflow=v_inflow, n_frames=1, return_frames=False,
        trajectory=trajectory, hull_geom=hull_geom,
        wavelength=wavelength, is_wind_tunnel=is_wind_tunnel,
    )
    if s_res_cached is not None:
        s_res = s_res_cached
    else:
        _, s_res = run_mhd_2d_resistive(
            mode, env_name, eta=eta_val, amp_b=amp_b, amp_f=amp_f,
            v_inflow=v_inflow, n_frames=1, return_frames=False,
            trajectory=trajectory, hull_geom=hull_geom,
            wavelength=wavelength, is_wind_tunnel=is_wind_tunnel,
        )
    df = s_res["f_tot"] - s_ideal["f_tot"]
    gain_pct = ((-s_res["f_tot"]) - (-s_ideal["f_tot"])) / max(abs(s_ideal["f_tot"]), 1e-6) * 100.0
    note_num = ""
    if s_res["eta"] <= 1.5 * s_res.get("eta_num_est", 0.03):
        note_num = f"  \n*Примечание: численная вязкость схемы Русанова `η_num ≈ {s_res['eta_num_est']:.3f}` сопоставима с физической `η`.*"
    return (
        f"**2D сжимаемая резистивная МГД — {s_res['mode'].capitalize()} | {env_name}**  \n"
        f"`β = {s_res['beta']:.2f}` | `d_i / L = {s_res['di_over_L']:.3g}` (**{s_res['valid_label']}**) | "
        f"`max|∇·B| ≈ {s_res.get('divb_peak', 0.0):.3f}`  \n\n"
        f"| Режим | `F_tot` | `F_gas` | `F_mag` (натяжение линий) | Вклад пересоединения `ΔF` |\n"
        f"|---|---|---|---|---|\n"
        f"| Идеальная МГД (`η = 0`) | `{s_ideal['f_tot']:+.4f}` | `{s_ideal['f_gas']:+.4f}` | `{s_ideal['f_mag']:+.4f}` | база |\n"
        f"| Резистивная МГД (`η = {s_res['eta']:.3f}`) | `{s_res['f_tot']:+.4f}` | `{s_res['f_gas']:+.4f}` | `{s_res['f_mag']:+.4f}` | **`{df:+.4f}` ({gain_pct:+.1f}%)** |\n"
        f"{note_num}"
    )


# ============================================================
# PART 4: 16:9 RENDERING & GRADIO INTERFACE
# ============================================================

def _clear_contour_set(cs):
    """Removes contour/contourf collections from the previous frame."""
    if cs is None:
        return
    try:
        for coll in getattr(cs, "collections", []):
            coll.remove()
    except Exception:
        pass
    try:
        cs.remove()
    except Exception:
        pass


def _clear_mag_artists(mag_artists: list):
    """Removes magnetic field matplotlib artists (contours, streamplots, quivers) from previous frame."""
    for art in mag_artists:
        if art is None:
            continue
        if hasattr(art, "lines") or hasattr(art, "arrows"):
            for sub_name in ("lines", "arrows"):
                sub = getattr(art, sub_name, None)
                if sub is not None:
                    try:
                        sub.remove()
                    except Exception:
                        pass
            continue
        _clear_contour_set(art)
    mag_artists.clear()


def generate_simulation_video(
    env_mode: str,
    wind_speed: float,
    disable_pitch_rotation: bool,
    mode: str,
    hull_shape: str,
    frequency: float,
    amplitude: float,
    wavelength: float,
    sharpness: float,
    surface_density: float,
    body_mass_scale: float,
    medium_temp: float,
    density: float,
    scale_pairs_by_density: bool,
    damping_val: float,
    show_capsule: bool,
    show_internal_cutaway: bool,
    show_microbio_particles: bool,
    show_stars: bool,
    cfd_vis_mode: str,
    cfd_glow_gain: float,
    show_dynamic_field: bool,
    show_particles_and_trails: bool,
    frames: int,
    n_pairs: int,
    charge_mod_depth: float = 1.0,
    pos_phase_shift: float = 0.40,
    nose_pos_suppress: float = 0.75,
    mag_pump_mode: str = "Off",
    b_strength: float = 1.0,
    b_mod_depth: float = 0.8,
    show_mag_field: bool = True,
    deform_with_hull: bool = True,
    mhd_env_name: str = DEFAULT_MHD_ENV,
    mhd_eta: float = 0.025,
    mhd_amp_b: float = 1.5,
    mhd_amp_f: float = 0.8,
    passive_resonator: bool = False,
    res_omega_ratio: float = 0.5,
    res_damping: float = 0.25,
    res_mass_frac: float = 0.35,
):
    no_pitch = bool(disable_pitch_rotation)
    show_cutaway = bool(show_internal_cutaway)
    show_cap = bool(show_capsule) and (not show_cutaway)
    show_microbio = bool(show_microbio_particles)
    show_stars_flag = bool(show_stars)
    show_dyn_field = bool(show_dynamic_field)
    show_mag_flag = bool(show_mag_field)
    mag_mode_key = _parse_mag_mode(mag_pump_mode)
    eff_amplitude = float(amplitude) if bool(deform_with_hull) else 0.0
    show_med = bool(show_particles_and_trails)
    hull_geom = get_hull_geom(show_cutaway, hull_shape=hull_shape)
    ship_x_local = get_ship_x_local(hull_geom)

    trajectory = run_simulation(
        mode=mode,
        density=density,
        scale_pairs_by_density=scale_pairs_by_density,
        surface_density=surface_density,
        body_mass_scale=body_mass_scale,
        damping_val=damping_val,
        medium_temp=medium_temp,
        frequency=frequency,
        amplitude=eff_amplitude,
        frames=frames,
        n_pairs=n_pairs,
        seed=SEED,
        env_mode=env_mode,
        wind_speed=wind_speed,
        cfd_vis_mode=cfd_vis_mode,
        cfd_glow_gain=cfd_glow_gain,
        show_dynamic_field=show_dyn_field,
        disable_pitch_rotation=no_pitch,
        sharpness=float(sharpness),
        wavelength=float(wavelength),
        show_internal_cutaway=show_cutaway,
        hull_shape=hull_shape,
        charge_mod_depth=float(charge_mod_depth),
        pos_phase_shift=float(pos_phase_shift),
        nose_pos_suppress=float(nose_pos_suppress),
        mag_mode=mag_pump_mode,
        b_strength=float(b_strength),
        b_mod_depth=float(b_mod_depth),
        show_mag_field=show_mag_flag,
        deform_with_hull=bool(deform_with_hull),
        passive_resonator=bool(passive_resonator),
        res_omega_ratio=float(res_omega_ratio),
        res_damping=float(res_damping),
        res_mass_frac=float(res_mass_frac),
    )
    n_rendered = len(trajectory)

    cfd_enabled = cfd_vis_mode != "Off"
    is_wind = isinstance(env_mode, str) and ("wind" in env_mode.lower() or "продувк" in env_mode.lower())
    flow_vx = float(wind_speed) if is_wind else 0.0

    is_mhd_reconn = (cfd_vis_mode == "MHD Reconnection")
    mhd_frames = []
    mhd_summary_md = ""
    if bool(passive_resonator) and trajectory:
        amps = np.array([float(fr.get("res_amp", 0.0)) for fr in trajectory], dtype=float)
        half_i = max(0, len(amps) // 2)
        q_rms = float(np.sqrt(np.mean(amps[half_i:] ** 2))) if len(amps) > 0 else 0.0
        q_peak = float(np.max(amps)) if len(amps) > 0 else 0.0
        mhd_summary_md = (
            f"**Пассивный 2-модовый резонатор** | `ω₀/ω_d = {float(res_omega_ratio):.2f}` | "
            f"`ζ = {float(res_damping):.2f}` | `m_eff/m_hull = {float(res_mass_frac):.2f}` | "
            f"`q_rms = {q_rms:.4f}` | `q_max = {q_peak:.4f}`\n\n"
        )
    if is_mhd_reconn:
        mhd_frames, mhd_stats = run_mhd_2d_resistive(
            mode=mode,
            env_name=mhd_env_name,
            eta=float(mhd_eta),
            amp_b=float(mhd_amp_b),
            amp_f=float(mhd_amp_f),
            v_inflow=(flow_vx if is_wind else 0.0),
            n_frames=n_rendered,
            return_frames=True,
            trajectory=trajectory,
            hull_geom=hull_geom,
            wavelength=float(wavelength),
            is_wind_tunnel=is_wind,
        )
        mhd_summary_md += compare_mhd_reconnection(
            mode=mode,
            env_name=mhd_env_name,
            eta=float(mhd_eta),
            amp_b=float(mhd_amp_b),
            amp_f=float(mhd_amp_f),
            s_res_cached=mhd_stats,
            trajectory=trajectory,
            hull_geom=hull_geom,
            wavelength=float(wavelength),
            is_wind_tunnel=is_wind,
            v_inflow=(flow_vx if is_wind else 0.0),
        )
    any_hull_visible = show_cap or show_cutaway or show_microbio

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(16, 9), dpi=80)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_xlim(0.0, BOX_X)
    ax.set_ylim(0.0, BOX_Y)
    ax.set_aspect("equal")
    ax.set_facecolor("#000000")
    fig.patch.set_facecolor("#000000")
    ax.set_axis_off()

    # Background stars (optional; pure black background when off)
    star_rng = np.random.default_rng(777)
    n_stars = 90
    star_x0 = star_rng.uniform(0.0, BOX_X, size=n_stars)
    star_y0 = star_rng.uniform(0.05, BOX_Y - 0.05, size=n_stars)
    star_sizes = star_rng.choice([1.5, 3.0, 5.5, 9.5], size=n_stars, p=[0.45, 0.30, 0.18, 0.07]) * 12.0
    star_alphas = star_rng.uniform(0.35, 0.90, size=n_stars)
    star_rgba = np.ones((n_stars, 4), dtype=float)
    star_rgba[:, 3] = star_alphas
    star_scatter = ax.scatter(
        star_x0, star_y0, s=star_sizes, c=star_rgba, edgecolors="none", zorder=0, visible=show_stars_flag
    )

    # Background CFD / Ion Flow / Ion Cocoon / Ion Waves field
    cfd_im = None
    mhd_line_state = {"artists": []}
    mhd_hud_text = ax.text(
        0.015, 0.975, "", transform=ax.transAxes,
        color="#e2e8f0", fontsize=11, fontweight="bold",
        va="top", ha="left", zorder=20,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#020617", edgecolor="#38bdf8", alpha=0.78),
        visible=is_mhd_reconn,
    )
    if is_mhd_reconn and mhd_frames:
        jz0 = mhd_frames[0]["jz"] * max(0.05, float(cfd_glow_gain) * 1.4)
        vmax0 = max(float(np.percentile(jz0, 99.0)), 0.1)
        cfd_im = ax.imshow(
            jz0,
            extent=[0.0, BOX_X, 0.0, BOX_Y],
            origin="lower",
            cmap=MHD_RECONN_CMAP,
            vmin=0.0,
            vmax=vmax0,
            alpha=0.92,
            interpolation="bicubic",
            aspect="auto",
            zorder=1,
        )
    elif cfd_enabled and trajectory[0]["field"] is not None:
        if cfd_vis_mode == "Ion Flow":
            active_cmap = ION_FLOW_CMAP
            alpha_val = 0.92
        elif cfd_vis_mode == "Ion Cocoon":
            active_cmap = ION_COCOON_CMAP
            alpha_val = 0.95
        elif cfd_vis_mode == "Ion Waves":
            active_cmap = ION_WAVES_CMAP
            alpha_val = 0.88
        else:
            active_cmap = CFD_CMAP
            alpha_val = 0.72

        cfd_im = ax.imshow(
            trajectory[0]["field"],
            extent=[0.0, BOX_X, 0.0, BOX_Y],
            origin="lower",
            cmap=active_cmap,
            vmin=trajectory[0]["vmin"],
            vmax=trajectory[0]["vmax"],
            alpha=alpha_val,
            interpolation="bicubic",
            aspect="auto",
            zorder=1,
        )

    contour_state = {"fill_pos": None, "fill_neg": None, "line_pos": None, "line_neg": None}
    mag_state = {"artists": []}

    # Metallic ship capsule (gradient layers)
    edge_rgb = np.array(mcolors.to_rgb("#ffffff"))
    core_rgb = np.array(mcolors.to_rgb("#374151"))
    t_layers = np.linspace(0.0, 1.0, CAPSULE_LAYERS)
    capsule_patches = []
    for idx_l, t_val in enumerate(t_layers):
        rgb_layer = (1.0 - t_val) * edge_rgb + t_val * core_rgb
        poly_layer = Polygon(
            np.zeros((10, 2)),
            closed=True,
            facecolor=rgb_layer,
            edgecolor="#ffffff" if idx_l == 0 else "none",
            linewidth=1.5 if idx_l == 0 else 0.0,
            alpha=0.98,
            zorder=4 + idx_l * 0.1,
            visible=show_cap,
        )
        ax.add_patch(poly_layer)
        capsule_patches.append(poly_layer)

    cutaway_artists = build_cutaway_ship_artists(ax, visible=show_cutaway)

    # Microbio physical particles assembly (body + internal neutral particles + surface dipole cores/electrons)
    microbio_hull_patch = Polygon(
        np.zeros((4, 2)),
        closed=True,
        facecolor="#2b3340",
        edgecolor="#64748b",
        linewidth=1.0,
        alpha=0.85,
        zorder=4,
        visible=show_microbio,
    )
    ax.add_patch(microbio_hull_patch)
    microbio_internal_scatter = ax.scatter(
        [], [], s=72, c="#b8c4d4", alpha=0.90, zorder=6, visible=show_microbio
    )
    microbio_hull_ions = ax.scatter(
        [], [], s=80, c="#ff9e8f", alpha=0.95, zorder=8, visible=show_microbio
    )
    microbio_hull_elecs = ax.scatter(
        [], [], s=60, c="#99d3ff", alpha=0.95, zorder=9, visible=show_microbio
    )

    # Free medium physical particles and their trails
    med_ions_scatter = ax.scatter([], [], s=44, c="#ff5555", alpha=0.90, zorder=13, visible=show_med)
    med_elecs_scatter = ax.scatter([], [], s=28, c="#3399ff", alpha=0.85, zorder=13, visible=show_med)
    trail_lines = [ax.plot([], [], linewidth=0.9, alpha=0.50, zorder=5, visible=show_med)[0] for _ in range(24)]

    def update(frame_idx: int):
        st = trajectory[frame_idx]
        center = st["hull_center"]
        angle = 0.0 if no_pitch else st["hull_angle"]
        phase_val = st["phase"]

        hull_unwrapped = _get_unwrapped_hull_poly(st["hull_pos"], center)

        if show_stars_flag:
            cur_star_x = np.mod(star_x0 + flow_vx * 0.02 * frame_idx * DT, BOX_X)
            cur_star_rgba = star_rgba.copy()
            if any_hull_visible and len(hull_unwrapped) >= 3:
                inside_stars = mask_points_inside_hull_periodic(
                    np.column_stack([cur_star_x, star_y0]), hull_unwrapped, center
                )
                cur_star_rgba[inside_stars, 3] = 0.0
            star_scatter.set_offsets(np.column_stack([cur_star_x, star_y0]))
            star_scatter.set_facecolor(cur_star_rgba)
            star_scatter.set_visible(True)
        else:
            star_scatter.set_visible(False)

        _clear_mag_artists(mhd_line_state["artists"])
        dynamic_mhd_lines = []
        if is_mhd_reconn and cfd_im is not None and frame_idx < len(mhd_frames):
            mf = mhd_frames[frame_idx]
            jz_cur = mf["jz"] * max(0.05, float(cfd_glow_gain) * 1.4)
            vmax_cur = max(float(np.percentile(jz_cur, 99.0)), 0.1)
            cfd_im.set_data(jz_cur)
            cfd_im.set_clim(0.0, vmax_cur)
            bx_m = np.nan_to_num(mf["bx"], nan=0.0)
            by_m = np.nan_to_num(mf["by"], nan=0.0)
            xm = (np.arange(bx_m.shape[1]) + 0.5) * (BOX_X / bx_m.shape[1])
            ym = (np.arange(bx_m.shape[0]) + 0.5) * (BOX_Y / bx_m.shape[0])
            sp_m = ax.streamplot(
                xm, ym, bx_m, by_m,
                color="#7dd3fc", density=0.95, linewidth=0.95, arrowsize=0.8, zorder=1.6,
            )
            sp_m.lines.set_alpha(0.55)
            sp_m.arrows.set_alpha(0.55)
            mhd_line_state["artists"].append(sp_m)
            dynamic_mhd_lines.extend([sp_m.lines, sp_m.arrows])
            mhd_hud_text.set_text(
                f"MHD Reconnection | {mhd_env_name} | η={float(mhd_eta):.3f} | "
                f"β={mhd_stats['beta']:.2f} | d_i/L={mhd_stats['di_over_L']:.3g}\n"
                f"F_tot={mf['f_tot']:+.4f}  F_gas={mf['f_gas']:+.4f}  F_mag={mf['f_mag']:+.4f}"
            )
            mhd_hud_text.set_visible(True)
        elif cfd_im is not None and st["field"] is not None:
            cfd_im.set_data(st["field"])
            cfd_im.set_clim(st["vmin"], st["vmax"])
            mhd_hud_text.set_visible(False)

        # Dynamic electric potential isolines Phi(x, y)
        for key in ("fill_pos", "fill_neg", "line_pos", "line_neg"):
            _clear_contour_set(contour_state[key])
            contour_state[key] = None

        dynamic_contour_artists = []
        if show_dyn_field and st["phi"] is not None:
            phi = st["phi"]
            valid_phi = phi[~np.isnan(phi)]
            if len(valid_phi) > 0:
                p_scale = max(float(np.percentile(np.abs(valid_phi), 97.5)), 0.25)
                pos_levels = np.linspace(0.08 * p_scale, 0.95 * p_scale, 6)
                neg_levels = np.linspace(-0.95 * p_scale, -0.08 * p_scale, 6)

                cf_pos = ax.contourf(
                    _PHI_X,
                    _PHI_Y,
                    phi,
                    levels=pos_levels,
                    cmap="Reds",
                    alpha=0.22,
                    extend="max",
                    zorder=2,
                )
                cf_neg = ax.contourf(
                    _PHI_X,
                    _PHI_Y,
                    phi,
                    levels=neg_levels,
                    cmap="Blues_r",
                    alpha=0.22,
                    extend="min",
                    zorder=2,
                )
                cl_pos = ax.contour(
                    _PHI_X,
                    _PHI_Y,
                    phi,
                    levels=pos_levels,
                    colors="#ff5a79",
                    linewidths=0.95,
                    alpha=0.72,
                    zorder=3,
                )
                cl_neg = ax.contour(
                    _PHI_X,
                    _PHI_Y,
                    phi,
                    levels=neg_levels,
                    colors="#38bdf8",
                    linewidths=0.95,
                    alpha=0.72,
                    zorder=3,
                )
                contour_state["fill_pos"] = cf_pos
                contour_state["fill_neg"] = cf_neg
                contour_state["line_pos"] = cl_pos
                contour_state["line_neg"] = cl_neg
                for cs in (cf_pos, cf_neg, cl_pos, cl_neg):
                    dynamic_contour_artists.extend(getattr(cs, "collections", []))

        # Magnetic field layer (zorder=2.5, between background field and ship hull)
        _clear_mag_artists(mag_state["artists"])
        dynamic_mag_artists = []
        if show_mag_flag and mag_mode_key != "off" and st.get("B_mag") is not None:
            b_mag = np.asarray(st["B_mag"], dtype=float)
            b_vec = np.asarray(st["B_vec"], dtype=float)
            if mag_mode_key == "magnetosonic":
                valid_bz = b_mag[np.isfinite(b_mag)]
                if len(valid_bz) > 0:
                    bz_lim = max(float(np.percentile(np.abs(valid_bz), 98.5)), 0.05)
                    bz_levels = np.linspace(-bz_lim, bz_lim, 11)
                    cf_b = ax.contourf(
                        _PHI_X,
                        _PHI_Y,
                        b_mag,
                        levels=bz_levels,
                        cmap="PuOr",
                        alpha=0.38,
                        extend="both",
                        zorder=2.5,
                    )
                    cl_b = ax.contour(
                        _PHI_X,
                        _PHI_Y,
                        b_mag,
                        levels=np.linspace(-0.9 * bz_lim, 0.9 * bz_lim, 7),
                        colors="#e9d5ff",
                        linewidths=0.75,
                        alpha=0.58,
                        zorder=2.55,
                    )
                    mag_state["artists"].extend([cf_b, cl_b])
                    for cs_b in (cf_b, cl_b):
                        dynamic_mag_artists.extend(getattr(cs_b, "collections", []))
            elif mag_mode_key == "alfvenic":
                bx = np.nan_to_num(b_vec[..., 0], nan=0.0)
                by = np.nan_to_num(b_vec[..., 1], nan=0.0)
                speed_b = np.nan_to_num(b_mag, nan=0.0)
                b_max = float(np.max(speed_b))
                if b_max > 1e-6:
                    norm_b = mcolors.Normalize(vmin=0.0, vmax=b_max)
                    sp_b = ax.streamplot(
                        _PHI_X,
                        _PHI_Y,
                        bx,
                        by,
                        color=speed_b,
                        cmap="cool",
                        norm=norm_b,
                        density=1.15,
                        linewidth=1.15,
                        arrowsize=0.9,
                        zorder=2.5,
                    )
                    sp_b.lines.set_alpha(0.75)
                    sp_b.arrows.set_alpha(0.75)
                    mag_state["artists"].append(sp_b)
                    dynamic_mag_artists.extend([sp_b.lines, sp_b.arrows])

        # Metallic ship capsule
        if show_cap:
            y_center_l, upper_l, lower_l = evaluate_capsule_local_shell(
                mode, phase_val, eff_amplitude, sharpness=float(sharpness),
                wavelength=float(wavelength), geom=hull_geom, modal_q=st.get("modal_q"),
            )
            polys_w = build_metallic_capsule_layers_world(
                ship_x_local,
                y_center_l,
                upper_l,
                lower_l,
                center,
                angle,
                n_layers=CAPSULE_LAYERS,
                power_p=1.6,
                geom=hull_geom,
            )
            for poly_patch, poly_pts in zip(capsule_patches, polys_w):
                poly_patch.set_xy(poly_pts)
                poly_patch.set_visible(True)
        else:
            for poly_patch in capsule_patches:
                poly_patch.set_visible(False)

        cutaway_changed = update_cutaway_ship_artists(
            cutaway_artists,
            visible=show_cutaway,
            mode=mode,
            phase=phase_val,
            amplitude=eff_amplitude,
            center=center,
            angle=angle,
            sharpness=float(sharpness),
            wavelength=float(wavelength),
        )

        # Microbio physical particles (hull contour + internal neutral particles + asymmetric dipole wave)
        if show_microbio:
            microbio_hull_patch.set_visible(True)
            microbio_internal_scatter.set_visible(True)
            microbio_hull_ions.set_visible(True)
            microbio_hull_elecs.set_visible(True)

            if len(hull_unwrapped) >= 3:
                microbio_hull_patch.set_xy(hull_unwrapped)

            if len(st["internal"]) > 0:
                int_uw = center[None, :] + minimum_image(st["internal"] - center[None, :])
                microbio_internal_scatter.set_offsets(int_uw)
            else:
                microbio_internal_scatter.set_offsets(np.empty((0, 2)))

            if len(st["hull_ions"]) > 0:
                ions_uw = center[None, :] + minimum_image(st["hull_ions"] - center[None, :])
                elecs_uw = center[None, :] + minimum_image(st["hull_elecs"] - center[None, :])
                microbio_hull_ions.set_offsets(ions_uw)
                microbio_hull_elecs.set_offsets(elecs_uw)

                ion_q = st["ion_q"]
                elec_q = st["elec_q"]
                pos_t = np.clip(ion_q / max(float(np.max(ion_q)), 1e-9), 0.0, 1.0)
                neg_t = np.clip(elec_q / max(float(np.max(elec_q)), 1e-9), 0.0, 1.0)
                ion_cols = np.column_stack([
                    (215 + 40 * pos_t) / 255.0,
                    (165 - 114 * pos_t) / 255.0,
                    (158 - 107 * pos_t) / 255.0,
                ])
                elec_cols = np.column_stack([
                    (153 - 118 * neg_t) / 255.0,
                    (211 - 71 * neg_t) / 255.0,
                    np.ones_like(neg_t),
                ])
                microbio_hull_ions.set_color(ion_cols)
                microbio_hull_elecs.set_color(elec_cols)
            else:
                microbio_hull_ions.set_offsets(np.empty((0, 2)))
                microbio_hull_elecs.set_offsets(np.empty((0, 2)))
        else:
            microbio_hull_patch.set_visible(False)
            microbio_internal_scatter.set_visible(False)
            microbio_hull_ions.set_visible(False)
            microbio_hull_elecs.set_visible(False)

        # Free medium particles and trails
        if show_med and len(st["pos"]) > 0:
            p_all = st["pos"]
            ions_pos = p_all[0::2]
            elecs_pos = p_all[1::2]

            if any_hull_visible and len(hull_unwrapped) >= 3:
                ions_in = mask_points_inside_hull_periodic(ions_pos, hull_unwrapped, center)
                elecs_in = mask_points_inside_hull_periodic(elecs_pos, hull_unwrapped, center)
                ions_vis = ions_pos[~ions_in]
                elecs_vis = elecs_pos[~elecs_in]
            else:
                ions_vis = ions_pos
                elecs_vis = elecs_pos

            med_ions_scatter.set_offsets(ions_vis if len(ions_vis) > 0 else np.empty((0, 2)))
            med_elecs_scatter.set_offsets(elecs_vis if len(elecs_vis) > 0 else np.empty((0, 2)))
            med_ions_scatter.set_visible(True)
            med_elecs_scatter.set_visible(True)

            trails = st["trails"]
            for idx_t, line in enumerate(trail_lines):
                if idx_t < len(trails) and len(trails[idx_t]) > 1:
                    tr = trails[idx_t]
                    if any_hull_visible and len(hull_unwrapped) >= 3:
                        tr_in = mask_points_inside_hull_periodic(tr, hull_unwrapped, center)
                        tr_masked = tr.copy()
                        tr_masked[tr_in] = np.nan
                    else:
                        tr_masked = tr
                    line.set_data(tr_masked[:, 0], tr_masked[:, 1])
                    line.set_color("#ff6666" if (idx_t % 2 == 0) else "#55aaff")
                    line.set_visible(True)
                else:
                    line.set_data([], [])
                    line.set_visible(False)
        else:
            med_ions_scatter.set_visible(False)
            med_elecs_scatter.set_visible(False)
            for line in trail_lines:
                line.set_visible(False)

        artists = [
            star_scatter,
            mhd_hud_text,
            *dynamic_mhd_lines,
            *dynamic_contour_artists,
            *dynamic_mag_artists,
            *capsule_patches,
            *cutaway_changed,
            microbio_hull_patch,
            microbio_internal_scatter,
            microbio_hull_ions,
            microbio_hull_elecs,
            med_ions_scatter,
            med_elecs_scatter,
            *trail_lines,
        ]
        if cfd_im is not None:
            artists.insert(0, cfd_im)
        return tuple(artists)

    ani = FuncAnimation(fig, update, frames=n_rendered, interval=1000 / FPS, blit=False)
    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_video.close()
    
    writer = FFMpegWriter(
        fps=FPS,
        bitrate=2400,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p"],
    )
    ani.save(tmp_video.name, writer=writer, dpi=80)
    plt.close(fig)
    return tmp_video.name, mhd_summary_md


# ============================================================
# GRADIO INTERFACE (ENGLISH, MOBILE-FRIENDLY VERTICAL SPACING)
# ============================================================
MOBILE_SPACING_CSS = """
.gradio-container,
.gradio-container .main,
.gradio-container .block,
.gradio-container .form,
.gradio-container .group,
.gradio-container .gr-group,
.gradio-container .gr-box,
.gradio-container .gr-panel {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.gradio-container {
    display: flex !important;
    flex-direction: column !important;
    max-width: 100% !important;
    width: 100% !important;
    gap: 2.7px !important;
    padding-left: 1.3px !important;
    padding-right: 1.3px !important;
}
.control-block {
    padding: 1.3px 0.7px !important;
    margin-bottom: 2px !important;
    border-radius: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.control-row {
    gap: 2.7px !important;
    margin-top: 1.3px !important;
    margin-bottom: 1.3px !important;
    background: transparent !important;
}
.control-row > div {
    min-width: 220px !important;
    margin-bottom: 1.3px !important;
    background: transparent !important;
}
.gradio-container label.wrap,
.gradio-container .gr-check-label {
    padding-top: 5px !important;
    padding-bottom: 5px !important;
    line-height: 1.35 !important;
}
"""


with gr.Blocks(title="Microbio 16:9") as demo:

    with gr.Group(elem_classes=["control-block"]):
        gr.Markdown("**Block 1 — Flight & Flow**")
        with gr.Row(elem_classes=["control-row"]):
            env_mode_radio = gr.Radio(
                choices=["Free flight", "Wind tunnel"],
                value="Free flight",
                label="Motion mode",
            )
            wind_speed_slider = gr.Slider(
                0.0, 4.0, value=1.5, step=0.05,
                label="Flow speed",
            )
        with gr.Row(elem_classes=["control-row"]):
            disable_pitch_chk = gr.Checkbox(
                value=False,
                label="Disable pitch rotation & lateral drift",
            )

    with gr.Group(elem_classes=["control-block"]):
        gr.Markdown("**Block 2 — Kinematics & Hull**")
        with gr.Row(elem_classes=["control-row"]):
            mode_radio = gr.Radio(
                choices=[
                    "Fish — traveling wave",
                    "Stingray — uniform wave",
                    "Jellyfish — symmetric oscillation",
                    "Peristaltic — worm wave",
                ],
                value="Fish — traveling wave",
                label="Kinematics",
            )
            hull_shape_radio = gr.Radio(
                choices=["Сигара", "Тик-так"],
                value=DEFAULT_HULL_SHAPE,
                label="Capsule shape",
            )
            frequency_slider = gr.Slider(0.01, 1.0, value=0.11, step=0.01, label="Frequency")
            amplitude_slider = gr.Slider(0.0, MAX_AMPLITUDE, value=0.25, step=0.02, label="Amplitude")
            wavelength_slider = gr.Slider(
                0.25, 2.0, value=1.1, step=0.05, label="Wavelength (hull lengths)"
            )
            sharpness_slider = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Sharpness (shock pulse)")
        with gr.Row(elem_classes=["control-row"]):
            charge_mod_depth_slider = gr.Slider(
                0.0, 1.0, value=1.0, step=0.05,
                label="Charge modulation depth",
            )
            pos_phase_shift_slider = gr.Slider(
                0.0, 1.0, value=0.40, step=0.05,
                label="Positive peak phase lag (π rad)",
            )
            nose_pos_suppress_slider = gr.Slider(
                0.0, 1.0, value=0.75, step=0.05,
                label="Nose / top (+) suppression",
            )
        with gr.Row(elem_classes=["control-row"]):
            surface_density_slider = gr.Slider(0.0, 10.0, value=0.5, step=0.1, label="Shell node density")
            body_mass_slider = gr.Slider(0.0, 10.0, value=0.0, step=0.1, label="Ship internal mass")
        with gr.Row(elem_classes=["control-row"]):
            mag_pump_radio = gr.Radio(
                choices=[
                    "Off",
                    "Magnetosonic (Traveling wave + nozzle)",
                    "Alfvénic (Longitudinal field + nozzle)",
                ],
                value="Off",
                label="Magnetic pumping (MHD)",
            )
            b_strength_slider = gr.Slider(
                0.0, 5.0, value=1.0, step=0.1,
                label="Magnetic field strength (B0)",
            )
            b_mod_depth_slider = gr.Slider(
                0.0, 1.0, value=0.8, step=0.05,
                label="Magnetic modulation depth",
            )
            deform_with_hull_chk = gr.Checkbox(
                value=True,
                label="Deform hull & magnetic field with wave",
            )
        with gr.Row(elem_classes=["control-row"]):
            passive_resonator_chk = gr.Checkbox(
                value=False,
                label="Passive 2-mode elastic resonator (driven by particles)",
            )
            res_omega_ratio_slider = gr.Slider(
                0.2, 3.0, value=0.5, step=0.1,
                label="Resonator natural freq ratio (ω0 / ωd)",
            )
            res_damping_slider = gr.Slider(
                0.05, 1.0, value=0.25, step=0.05,
                label="Resonator damping (ζ)",
            )
            res_mass_frac_slider = gr.Slider(
                0.1, 2.0, value=0.35, step=0.05,
                label="Effective modal mass (m_eff / m_hull)",
            )

    with gr.Group(elem_classes=["control-block"]):
        gr.Markdown("**Block 3 — Medium & CFD**")
        with gr.Row(elem_classes=["control-row"]):
            medium_temp_slider = gr.Slider(0.0, MEDIUM_TEMP_MAX, value=MEDIUM_TEMP_DEFAULT, step=0.001, label="Medium temperature")
            density_slider = gr.Slider(0.2, 3.0, value=0.2, step=0.1, label="Medium density")
            damping_slider = gr.Slider(0.0, 1.0, value=DAMPING, step=0.005, label="CFD damping")
        with gr.Row(elem_classes=["control-row"]):
            scale_pairs_by_density_chk = gr.Checkbox(
                value=False,
                label="Scale particle count by medium density",
            )

    with gr.Group(elem_classes=["control-block"]):
        gr.Markdown("**Block 3b — 2D Compressible Resistive MHD (Reconnection)**")
        with gr.Row(elem_classes=["control-row"]):
            mhd_env_dropdown = gr.Dropdown(
                choices=list(MHD_ENV_PRESETS.keys()),
                value=DEFAULT_MHD_ENV,
                label="MHD environment preset (density / B0 / d_i)",
            )
            mhd_eta_slider = gr.Slider(
                0.0, 0.08, value=0.025, step=0.005,
                label="Magnetic resistivity (η: 0 = ideal, >0 = reconnection)",
            )
        with gr.Row(elem_classes=["control-row"]):
            mhd_amp_b_slider = gr.Slider(
                0.2, 2.5, value=1.5, step=0.1,
                label="MHD coil field amplitude (amp_b)",
            )
            mhd_amp_f_slider = gr.Slider(
                0.2, 2.0, value=0.8, step=0.1,
                label="MHD wave forcing amplitude (amp_f)",
            )

    with gr.Group(elem_classes=["control-block"]):
        gr.Markdown("**Block 4 — Visualization & Fields**")
        with gr.Row(elem_classes=["control-row"]):
            show_capsule_chk = gr.Checkbox(value=True, label="Metallic ship capsule")
            show_internal_cutaway_chk = gr.Checkbox(value=False, label="Internal ship structure (cutaway)")
            show_microbio_chk = gr.Checkbox(value=False, label="Microbio physical particles")
        with gr.Row(elem_classes=["control-row"]):
            show_dyn_field_chk = gr.Checkbox(value=True, label="Dynamic field")
            show_mag_field_chk = gr.Checkbox(value=True, label="Magnetic field (B-lines / Bz)")
            show_particles_trails_chk = gr.Checkbox(value=True, label="Particles and trails")
            show_stars_chk = gr.Checkbox(value=True, label="Background stars")
        with gr.Row(elem_classes=["control-row"]):
            cfd_vis_radio = gr.Radio(
                choices=["Ion Flow", "Ion Cocoon", "Ion Waves", "Vortices", "Pressure", "MHD Reconnection", "Off"],
                value="Ion Flow",
                label="Background field",
            )
            cfd_glow_slider = gr.Slider(0.01, 1.0, value=0.6, step=0.01, label="Brightness")

    with gr.Group(elem_classes=["control-block"]):
        gr.Markdown("**Block 5 — Simulation Scale**")
        with gr.Row(elem_classes=["control-row"]):
            frames_slider = gr.Slider(40, 1000, value=120, step=10, label="Number of frames")
            n_pairs_slider = gr.Slider(10, 300, value=40, step=10, label="Number of particles (pairs)")

    with gr.Row(elem_classes=["control-row"]):
        run_btn = gr.Button("Generate Video", variant="primary")
        mhd_cmp_btn = gr.Button("Compare Ideal (η=0) vs Resistive MHD", variant="secondary")
    video_out = gr.Video(label="16:9 Visualization (.mp4)", autoplay=True)
    mhd_summary_out = gr.Markdown(value="", label="2D Resistive MHD Telemetry")

    run_btn.click(
        generate_simulation_video,
        inputs=[
            env_mode_radio,
            wind_speed_slider,
            disable_pitch_chk,
            mode_radio,
            hull_shape_radio,
            frequency_slider,
            amplitude_slider,
            wavelength_slider,
            sharpness_slider,
            surface_density_slider,
            body_mass_slider,
            medium_temp_slider,
            density_slider,
            scale_pairs_by_density_chk,
            damping_slider,
            show_capsule_chk,
            show_internal_cutaway_chk,
            show_microbio_chk,
            show_stars_chk,
            cfd_vis_radio,
            cfd_glow_slider,
            show_dyn_field_chk,
            show_particles_trails_chk,
            frames_slider,
            n_pairs_slider,
            charge_mod_depth_slider,
            pos_phase_shift_slider,
            nose_pos_suppress_slider,
            mag_pump_radio,
            b_strength_slider,
            b_mod_depth_slider,
            show_mag_field_chk,
            deform_with_hull_chk,
            mhd_env_dropdown,
            mhd_eta_slider,
            mhd_amp_b_slider,
            mhd_amp_f_slider,
            passive_resonator_chk,
            res_omega_ratio_slider,
            res_damping_slider,
            res_mass_frac_slider,
        ],
        outputs=[video_out, mhd_summary_out],
    )

    mhd_cmp_btn.click(
        compare_mhd_reconnection,
        inputs=[
            mode_radio,
            mhd_env_dropdown,
            mhd_eta_slider,
            mhd_amp_b_slider,
            mhd_amp_f_slider,
        ],
        outputs=[mhd_summary_out],
    )

if __name__ == "__main__":
    demo.launch(css=MOBILE_SPACING_CSS)
