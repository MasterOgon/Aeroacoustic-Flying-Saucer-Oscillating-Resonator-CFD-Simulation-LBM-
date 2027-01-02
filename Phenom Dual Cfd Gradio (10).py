"""
Dual-Solver CFD Simulator with Real-Time Local Flow-Direction Excess-Pressure Impulse Flip
(0 extra parameters / coefficients):
  - Subsonic:  LBM D2Q9 (exact moving bounce-back + covered/fresh momentum correction)
  - Supersonic: 2D Compressible Euler FVM (Rusanov flux + moving slip-wall ghost states)

All kinematics modes included:
  - Перистальтика (волна сжатия)  — exact from Magalf Mhd Reconnection (3).py
  - Рыба (бегущая волна)          — exact from Magalf Mhd Reconnection (3).py
  - Скат (равномерная волна)      — exact from Magalf Mhd Reconnection (3).py
  - Медуза (изгиб / хлопок)       — exact from Magalf Mhd Reconnection (3).py
  - Инерциоид (продольный X)      — sharp asymmetric pulse-jerk (decoupled f >= 0.5 Hz)
  - Инерциоид (поперечный Y)      — sharp asymmetric pulse-jerk (decoupled f >= 0.5 Hz)

Modern color visualization (zero black-and-white), fast NumPy -> imageio MP4 encoding,
Matplotlib 3.9+/3.10+ compatible, Hugging Face Spaces CPU-friendly.
"""

import math
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import imageio.v2 as imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

try:
    import gradio as gr
    HAS_GRADIO = True
except ImportError:
    HAS_GRADIO = False


# ===========================================================================
# Hull Presets (from Magalf Mhd Reconnection (3).py) & Mode List
# ===========================================================================
HULL_PRESETS = {
    "Сигара":  {"length": 2.40, "r_max": 0.15, "cap_start": 0.80},  # 8:1
    "Тик-так": {"length": 1.53, "r_max": 0.22, "cap_start": 0.62},  # ~3.48:1
}

MOTION_MODES = [
    "Перистальтика (волна сжатия)",
    "Рыба (бегущая волна)",
    "Скат (равномерная волна)",
    "Медуза (изгиб / хлопок)",
    "Инерциоид (продольный X)",
    "Инерциоид (поперечный Y)",
]

VIS_MODES = [
    "Шлирен (Turbo)",
    "Давление (Coolwarm)",
    "Скорость / Мах (Plasma)",
    "Завихренность (Magma)",
    "Плотность (Viridis)",
]


# ===========================================================================
# Exact Geometry & Kinematics (zero phenomenology)
# ===========================================================================
def b_radius_profile(x_norm: np.ndarray, r_max: float, cap_start: float) -> np.ndarray:
    abs_x = np.abs(x_norm)
    cap_t = np.clip((abs_x - cap_start) / max(1.0 - cap_start, 1e-6), 0.0, 1.0)
    return np.where(abs_x < cap_start, r_max, r_max * np.sqrt(np.maximum(0.0, 1.0 - cap_t ** 2)))


def pulse_jerk_stroke(phase: float, asymmetry: float):
    """
    C1-smooth periodic rigid-body stroke in [-1, 1].
    Decouples frequency (down to 0.5-1.0 Hz) from peak jerk speed.
    """
    u = (phase % (2.0 * math.pi)) / (2.0 * math.pi)
    w_fast = 0.50 - 0.42 * float(np.clip(asymmetry / 10.0, 0.0, 1.0))
    w_slow = 1.0 - w_fast
    if u < w_fast:
        t = u / w_fast
        s = -math.cos(math.pi * t)
        ds_dp = (0.5 / w_fast) * math.sin(math.pi * t)
    else:
        t = (u - w_fast) / w_slow
        s = math.cos(math.pi * t)
        ds_dp = -(0.5 / w_slow) * math.sin(math.pi * t)
    return s, ds_dp, w_slow / w_fast


def evaluate_body_mask_and_velocity(
    X, Y, cx, cy, half_len, r_max, cap_start,
    motion_mode, phase, dphase_dt, wavelength, amp_frac, asymmetry, wave_dir=+1
):
    """
    Returns (mask, v_def_x, v_def_y) on the 2D grid (X, Y).
      - For wave modes: wave travels in +X when wave_dir=+1 (or -X when wave_dir=-1).
      - For Медуза: bell bends vertically along Y with asymmetric up/down speed.
      - For Инерциоид X/Y: rigid capsule translates with sharp asymmetric jerk.
    """
    sh = float(np.clip(asymmetry / 10.0, 0.0, 1.0))
    k = 2.0 * math.pi / max(float(wavelength), 0.25)

    # --- Rigid-body Inerzioid modes ---
    if motion_mode.startswith("Инерциоид"):
        is_x = "X" in motion_mode
        s_val, ds_dp, _ = pulse_jerk_stroke(phase, asymmetry)
        amp_len = float(amp_frac) * half_len * 0.65
        dx_off = amp_len * s_val if is_x else 0.0
        dy_off = amp_len * s_val if not is_x else 0.0
        vx_def = amp_len * ds_dp * dphase_dt if is_x else 0.0
        vy_def = amp_len * ds_dp * dphase_dt if not is_x else 0.0

        dx = X - (cx + dx_off)
        dy = Y - (cy + dy_off)
        x_norm = dx / max(half_len, 1e-6)
        r_prof = b_radius_profile(np.clip(x_norm, -1.0, 1.0), r_max, cap_start)
        mask = (np.abs(x_norm) <= 1.0) & (np.abs(dy) <= r_prof)
        v_def_x = np.full_like(X, vx_def, dtype=np.float64)
        v_def_y = np.full_like(Y, vy_def, dtype=np.float64)
        return mask, v_def_x, v_def_y

    # --- Deformable modes from Magalf Mhd Reconnection (3).py ---
    dx = X - cx
    dy = Y - cy
    x_norm = dx / max(half_len, 1e-6)
    inside_x = np.abs(x_norm) <= 1.0
    xn = np.clip(x_norm, -1.0, 1.0)
    s = 0.5 * (xn + 1.0)
    r_base = b_radius_profile(xn, r_max, cap_start)
    env_bow = np.maximum(0.0, 1.0 - xn ** 2)

    if motion_mode.startswith("Перистальтика"):
        wave_arg = phase - wave_dir * k * s
        rad_amp = float(amp_frac) * r_max
        r_raw = r_base + rad_amp * env_bow * np.sin(wave_arg)
        r_floor = 0.15 * r_max
        r_cur = np.maximum(r_floor, r_raw)
        dr_dt = np.where(r_raw > r_floor, rad_amp * env_bow * np.cos(wave_arg) * dphase_dt, 0.0)
        mask = inside_x & (np.abs(dy) <= r_cur)
        return mask, np.zeros_like(X), np.sign(dy) * dr_dt

    if motion_mode.startswith("Медуза"):
        asym_phase = phase + (0.45 + 0.45 * sh) * math.sin(phase) + (0.15 * sh) * math.sin(2.0 * phase)
        d_asym_dp = 1.0 + (0.45 + 0.45 * sh) * math.cos(phase) + (0.30 * sh) * math.cos(2.0 * phase)
        bow_amp = float(amp_frac) * 1.45 * r_max
        yc = bow_amp * math.sin(asym_phase) * env_bow
        vy_def = bow_amp * math.cos(asym_phase) * d_asym_dp * dphase_dt * env_bow
        mask = inside_x & (np.abs(dy - yc) <= r_base)
        return mask, np.zeros_like(X), vy_def

    # Fish or Stingray traveling bending wave
    if motion_mode.startswith("Скат"):
        n_waves = max(k / (2.0 * math.pi), 1.0)
        env_w = np.ones_like(s)
        wave_amp = float(amp_frac) * 1.15 * r_max / math.sqrt(n_waves)
    else:  # Рыба
        env_w = np.maximum(0.0, s) ** 1.35 if wave_dir > 0 else np.maximum(0.0, 1.0 - s) ** 1.35
        wave_amp = float(amp_frac) * 1.35 * r_max

    phase_sh = phase - 0.30 * math.pi
    asym_p = phase + sh * (0.40 * math.sin(2.0 * phase_sh) + 0.06 * math.sin(4.0 * phase_sh))
    d_asym_dp = 1.0 + sh * (0.80 * math.cos(2.0 * phase_sh) + 0.24 * math.cos(4.0 * phase_sh))
    wave_arg = asym_p - wave_dir * k * s
    yc = wave_amp * env_w * np.sin(wave_arg)
    vy_def = wave_amp * env_w * np.cos(wave_arg) * d_asym_dp * dphase_dt
    mask = inside_x & (np.abs(dy - yc) <= r_base)
    return mask, np.zeros_like(X), vy_def


def peak_def_speed_factor(motion_mode, half_len, r_max, wavelength, amp_frac, asymmetry):
    """Estimates peak d(wall_pos)/d(phase) for clean velocity/Mach scaling."""
    sh = float(np.clip(asymmetry / 10.0, 0.0, 1.0))
    if motion_mode.startswith("Инерциоид"):
        w_fast = 0.50 - 0.42 * sh
        return max(float(amp_frac) * half_len * 0.65 * (0.5 / w_fast), 1e-4)
    if motion_mode.startswith("Перистальтика"):
        return max(float(amp_frac) * r_max, 1e-4)
    if motion_mode.startswith("Медуза"):
        return max(float(amp_frac) * 1.45 * r_max * (1.0 + 0.45 + 0.60 * sh), 1e-4)
    k = 2.0 * math.pi / max(float(wavelength), 0.25)
    if motion_mode.startswith("Скат"):
        return max(float(amp_frac) * 1.15 * r_max / math.sqrt(max(k / (2.0 * math.pi), 1.0)) * (1.0 + sh), 1e-4)
    return max(float(amp_frac) * 1.35 * r_max * (1.0 + sh), 1e-4)


# ===========================================================================
# Modern Color Rendering (zero grayscale)
# ===========================================================================
class IsotropicWallImpulseFlip:
    """
    Изотропное безпараметровое правило инверсии накопленного импульса избыточного давления
    по ТЕКУЩЕМУ вектору давления/потока на ячейке без запоминания направления
    (0 доп. коэффициентов, без привязки к нормали и без хранения dir_x/dir_y):
      - Работает строго с ИЗБЫТОЧНЫМ давлением (p - p0 в Euler, f_i + f_r - 2*W_i*rho0 в LBM),
        чтобы атмосферное p0 строго сокращалось по замкнутому контуру.
      - На каждой грани/ссылке хранится только накопленный импульс cell_J = ∫ dF_exc dt
        в системе координат корпуса (чтобы дрейф не терял ячейку).
      - Вектор направления НЕ запоминается: на каждом шаге используется текущий вектор
        силы избыточного давления dF_exc, давящий на ячейку в данный момент времени.
      - Когда dF_exc · cell_J < 0 (текущее давление направлено против накопленного импульса),
        испускается импульс -2 * cell_J и аккумулятор ячейки обнуляется.
    """

    def __init__(self, n_channels: int, nx: int, ny: int):
        self.jx = np.zeros((n_channels, nx, ny), dtype=np.float64)
        self.jy = np.zeros((n_channels, nx, ny), dtype=np.float64)
        self.nx = nx
        self.ny = ny

    def update_channel(self, ch: int, ix, iy, shift_x: int, shift_y: int,
                       dfx_exc, dfy_exc, dt: float):
        """
        Обновляет один канал (грань Euler или направление ссылки LBM) строго по текущему
        вектору силы избыточного давления (dfx_exc, dfy_exc).
        Возвращает (flip_jx, flip_jy) — суммарный импульс инверсии за шаг.
        """
        lx = np.clip(ix - shift_x, 0, self.nx - 1)
        ly = np.clip(iy - shift_y, 0, self.ny - 1)

        jx_p = self.jx[ch, lx, ly]
        jy_p = self.jy[ch, lx, ly]
        has_j = (jx_p != 0.0) | (jy_p != 0.0)
        dot = dfx_exc * jx_p + dfy_exc * jy_p
        flipped = has_j & (dot < 0.0)

        flip_jx = 0.0
        flip_jy = 0.0
        if np.any(flipped):
            fx_fl = lx[flipped]
            fy_fl = ly[flipped]
            flip_jx = -2.0 * float(np.sum(self.jx[ch, fx_fl, fy_fl]))
            flip_jy = -2.0 * float(np.sum(self.jy[ch, fx_fl, fy_fl]))
            self.jx[ch, fx_fl, fy_fl] = 0.0
            self.jy[ch, fx_fl, fy_fl] = 0.0

        # Накапливаем импульс избыточного давления текущего шага
        self.jx[ch, lx, ly] += dfx_exc * dt
        self.jy[ch, lx, ly] += dfy_exc * dt
        return flip_jx, flip_jy

def _render_color_frame(rho, ux, uy, p_field, mask, vis_mode, dx, dy, ma_ref=1.0):
    fluid = ~mask
    if vis_mode == "Шлирен (Turbo)":
        gx = np.abs(np.roll(rho, -1, axis=0) - np.roll(rho, 1, axis=0)) / (2.0 * dx)
        gy = np.abs(np.roll(rho, -1, axis=1) - np.roll(rho, 1, axis=1)) / (2.0 * dy)
        sch = np.nan_to_num(np.sqrt(gx * gx + gy * gy), nan=0.0, posinf=0.0, neginf=0.0)
        # Mild log compression makes subtle shock/pressure waves pop vividly in color
        sch_log = np.log1p(sch * 6.0 / max(float(np.percentile(sch[fluid], 95.0)) if np.any(fluid) else 1.0, 1e-6))
        vmax = max(float(np.percentile(sch_log[fluid], 99.5)) if np.any(fluid) else 1.0, 0.2)
        data, cmap_name, vmin, vmax = sch_log, "turbo", 0.0, vmax
    elif vis_mode == "Давление (Coolwarm)":
        p0 = float(np.median(p_field[fluid])) if np.any(fluid) else 1.0
        dp = np.nan_to_num(p_field - p0, nan=0.0, posinf=0.0, neginf=0.0)
        vlim = max(float(np.percentile(np.abs(dp[fluid]), 99.0)) if np.any(fluid) else 1e-4, 1e-5)
        data, cmap_name, vmin, vmax = dp, "coolwarm", -vlim, vlim
    elif vis_mode == "Скорость / Мах (Plasma)":
        spd = np.nan_to_num(np.sqrt(ux * ux + uy * uy), nan=0.0, posinf=ma_ref, neginf=0.0)
        vmax = max(float(np.percentile(spd[fluid], 99.5)) if np.any(fluid) else ma_ref, 1e-5)
        data, cmap_name, vmin, vmax = spd, "plasma", 0.0, vmax
    elif vis_mode == "Завихренность (Magma)":
        vort = (
            (np.roll(uy, -1, axis=0) - np.roll(uy, 1, axis=0)) / (2.0 * dx)
            - (np.roll(ux, -1, axis=1) - np.roll(ux, 1, axis=1)) / (2.0 * dy)
        )
        v_abs = np.nan_to_num(np.abs(vort), nan=0.0, posinf=0.0, neginf=0.0)
        vmax = max(float(np.percentile(v_abs[fluid], 99.5)) if np.any(fluid) else 1e-4, 1e-5)
        data, cmap_name, vmin, vmax = v_abs, "magma", 0.0, vmax
    else:  # Плотность (Viridis)
        r_med = float(np.median(rho[fluid])) if np.any(fluid) else 1.0
        dv = max(float(np.percentile(np.abs(rho[fluid] - r_med), 99.0)) if np.any(fluid) else 0.02, 1e-4)
        data, cmap_name, vmin, vmax = np.nan_to_num(rho, nan=r_med), "viridis", r_med - dv, r_med + dv

    norm = np.clip((data - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    rgba = matplotlib.colormaps[cmap_name](norm.T[::-1])
    rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    # Sleek metallic-slate body color with crisp bright cyan rim
    bm = mask.T[::-1]
    rim = bm & (
        (~np.roll(bm, 1, axis=0)) | (~np.roll(bm, -1, axis=0))
        | (~np.roll(bm, 1, axis=1)) | (~np.roll(bm, -1, axis=1))
    )
    rgb[bm] = (38, 52, 72)
    rgb[rim] = (125, 225, 255)
    return rgb


def _save_video(frames, fps=25):
    if not frames:
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    if HAS_IMAGEIO:
        try:
            with imageio.get_writer(tmp.name, fps=fps, codec="libx264", macro_block_size=1) as w:
                for fr in frames:
                    w.append_data(fr)
            return tmp.name
        except Exception:
            pass
    import matplotlib.animation as animation
    fig, ax = plt.subplots(figsize=(6.4, 3.2), facecolor="#0b101b")
    ax.axis("off")
    fig.tight_layout(pad=0.0)
    ims = [[ax.imshow(fr, animated=True)] for fr in frames]
    ani = animation.ArtistAnimation(fig, ims, interval=1000 // fps, blit=False)
    ani.save(tmp.name, fps=fps, extra_args=["-vcodec", "libx264"])
    plt.close(fig)
    return tmp.name


# ===========================================================================
# Solver 1: Classic LBM D2Q9 (ZERO phenomenology)
# ===========================================================================
C_LBM = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=np.int32)
OPP_LBM = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int32)
W_LBM = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=np.float64)


def _lbm_eq(rho, ux, uy):
    usqr = ux * ux + uy * uy
    feq = np.empty((9,) + rho.shape, dtype=np.float64)
    for i in range(9):
        cu = 3.0 * (C_LBM[i, 0] * ux + C_LBM[i, 1] * uy)
        feq[i] = W_LBM[i] * rho * (1.0 + cu + 0.5 * cu * cu - 1.5 * usqr)
    return feq


def run_lbm_classic(
    nx=200, ny=100, steps=1600, motion_mode=MOTION_MODES[0], hull_shape="Сигара",
    free_flight=True, freq_hz=1.0, peak_ma=0.14, wavelength=2.0, amp_frac=0.45,
    asymmetry=8.0, wave_dir=+1, tau=0.58, enable_safety=True,
    vis_mode=VIS_MODES[0], make_video=True, frame_stride=8,
):
    nx, ny, steps = int(nx), int(ny), int(steps)
    preset = HULL_PRESETS.get(hull_shape, HULL_PRESETS["Сигара"])
    L = 0.42 * nx
    half_len = 0.5 * L
    r_max = L * (preset["r_max"] / preset["length"])
    cap_start = preset["cap_start"]

    spd_fac = peak_def_speed_factor(motion_mode, half_len, r_max, wavelength, amp_frac, asymmetry)
    v_peak = float(peak_ma) / math.sqrt(3.0)
    dphase = min(v_peak / spd_fac, 0.045)
    period_steps = 2.0 * math.pi / max(dphase, 1e-6)
    dt_phys = (1.0 / max(freq_hz, 0.2)) / max(period_steps, 1.0)
    omega = 1.0 / max(tau, 0.51)

    X, Y = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64), indexing="ij")
    margin = max(10, int(0.06 * nx))
    sponge = np.zeros((nx, ny), dtype=np.float64)
    for idx in range(margin):
        val = ((margin - idx) / margin) ** 2 * 0.15
        sponge[idx, :] = np.maximum(sponge[idx, :], val)
        sponge[-1 - idx, :] = np.maximum(sponge[-1 - idx, :], val)
        sponge[:, idx] = np.maximum(sponge[:, idx], val)
        sponge[:, -1 - idx] = np.maximum(sponge[:, -1 - idx], val)

    rho0 = 1.0
    feq_rest = _lbm_eq(np.ones((nx, ny)), np.zeros((nx, ny)), np.zeros((nx, ny)))
    f = feq_rest.copy()

    cx0, cy0 = 0.5 * nx, 0.5 * ny
    cx, cy, vx, vy, phase = cx0, cy0, 0.0, 0.0, 0.0
    prev_mask, _, _ = evaluate_body_mask_and_velocity(
        X, Y, cx, cy, half_len, r_max, cap_start,
        motion_mode, phase, dphase, wavelength, amp_frac, asymmetry, wave_dir
    )
    body_mass = max(float(np.sum(prev_mask)) * 1.5, 10.0)

    wall_flip = IsotropicWallImpulseFlip(8, nx, ny)
    t_hist, fx_hist, fy_hist, vx_hist, vy_hist, dx_hist, dy_hist, ma_hist = [], [], [], [], [], [], [], []
    frames = []
    blew_up, blowup_step, blowup_reason = False, None, ""

    for step in range(steps):
        phase += dphase
        mask, vw_def_x, vw_def_y = evaluate_body_mask_and_velocity(
            X, Y, cx, cy, half_len, r_max, cap_start,
            motion_mode, phase, dphase, wavelength, amp_frac, asymmetry, wave_dir
        )

        rho = np.sum(f, axis=0)
        if not enable_safety and (not np.all(np.isfinite(rho)) or np.any(rho <= 0.0)):
            blew_up, blowup_step, blowup_reason = True, step, "Отрицательная/NaN плотность в LBM"
            break
        rho_s = np.maximum(rho, 1e-6) if enable_safety else rho
        ux = np.sum(f * C_LBM[:, 0].reshape(9, 1, 1), axis=0) / rho_s
        uy = np.sum(f * C_LBM[:, 1].reshape(9, 1, 1), axis=0) / rho_s
        if enable_safety:
            ux = np.clip(ux, -0.32, 0.32)
            uy = np.clip(uy, -0.32, 0.32)

        fluid = ~mask
        ma_now = float(np.max(np.sqrt(ux[fluid] ** 2 + uy[fluid] ** 2))) * math.sqrt(3.0) if np.any(fluid) else 0.0

        feq = _lbm_eq(rho_s, ux, uy)
        f_col = f * (1.0 - omega) + omega * feq
        for i in range(9):
            f[i] = f_col[i] * (1.0 - sponge) + feq_rest[i] * sponge

        f_str = np.empty_like(f)
        for i in range(9):
            f_str[i] = np.roll(f[i], (int(C_LBM[i, 0]), int(C_LBM[i, 1])), axis=(0, 1))

        # Exact covered / fresh momentum accounting
        covered = (~prev_mask) & mask
        fresh = prev_mask & (~mask)
        c_px = float(np.sum(f_str[:, covered] * C_LBM[:, 0].reshape(9, 1))) if np.any(covered) else 0.0
        c_py = float(np.sum(f_str[:, covered] * C_LBM[:, 1].reshape(9, 1))) if np.any(covered) else 0.0
        r_px, r_py = 0.0, 0.0
        if np.any(fresh):
            n_fr = int(np.sum(fresh))
            u_fx = vx + vw_def_x[fresh]
            u_fy = vy + vw_def_y[fresh]
            f_str[:, fresh] = _lbm_eq(np.full(n_fr, rho0), u_fx, u_fy)
            r_px = float(np.sum(rho0 * u_fx))
            r_py = float(np.sum(rho0 * u_fy))

        # Shift to body-local coordinates (tracks CM + rigid stroke offset)
        is_rigid = motion_mode.startswith("Инерциоид")
        if is_rigid:
            s_val, _, _ = pulse_jerk_stroke(phase, asymmetry)
            amp_len = float(amp_frac) * half_len * 0.65
            dx_off = amp_len * s_val if "X" in motion_mode else 0.0
            dy_off = amp_len * s_val if "X" not in motion_mode else 0.0
        else:
            dx_off, dy_off = 0.0, 0.0
        shift_x = int(round((cx + dx_off) - cx0))
        shift_y = int(round((cy + dy_off) - cy0))

        # Exact moving bounce-back with local deformation + CM velocity
        # + isotropic per-link normal excess-pressure impulse flip
        f_post = f_str.copy()
        hydro_fx, hydro_fy = 0.0, 0.0
        flip_jx_tot, flip_jy_tot = 0.0, 0.0
        for i in range(1, 9):
            io = int(OPP_LBM[i])
            cxi, cyi = int(C_LBM[i, 0]), int(C_LBM[i, 1])
            bm = (~mask) & np.roll(mask, (-cxi, -cyi), axis=(0, 1))
            if np.any(bm):
                vd_x = np.roll(vw_def_x, (-cxi, -cyi), axis=(0, 1))[bm]
                vd_y = np.roll(vw_def_y, (-cxi, -cyi), axis=(0, 1))[bm]
                uwx = vx + vd_x
                uwy = vy + vd_y
                mt = 6.0 * W_LBM[i] * rho0 * (cxi * uwx + cyi * uwy)
                fi = f_str[i, bm]
                fr = fi - mt
                f_post[io, bm] = fr
                hydro_fx += float(np.sum(cxi * (fi + fr)))
                hydro_fy += float(np.sum(cyi * (fi + fr)))

                if is_rigid:
                    # Excess pressure impulse on solid link: subtract ambient 2 * W_i * rho0
                    p_exc_link = (fi + fr) - 2.0 * W_LBM[i] * rho0
                    dfx_exc = cxi * p_exc_link
                    dfy_exc = cyi * p_exc_link
                    ix, iy = np.nonzero(bm)
                    fjx, fjy = wall_flip.update_channel(i - 1, ix, iy, shift_x, shift_y, dfx_exc, dfy_exc, 1.0)
                    flip_jx_tot += fjx
                    flip_jy_tot += fjy

        f = f_post
        prev_mask = mask.copy()

        fx_tot = hydro_fx - (r_px - c_px)
        fy_tot = hydro_fy - (r_py - c_py)

        if free_flight:
            vx += (fx_tot + flip_jx_tot) / body_mass
            vy += (fy_tot + flip_jy_tot) / body_mass
            cx += vx
            cy += vy
            padx = half_len + margin + 2.0
            pady = r_max * 2.2 + margin + 2.0
            if cx < padx or cx > nx - padx:
                vx, cx = 0.0, float(np.clip(cx, padx, nx - padx))
            if cy < pady or cy > ny - pady:
                vy, cy = 0.0, float(np.clip(cy, pady, ny - pady))

        t_hist.append((step + 1) * dt_phys * 1000.0)
        fx_hist.append(fx_tot)
        fy_hist.append(fy_tot)
        vx_hist.append(vx)
        vy_hist.append(vy)
        dx_hist.append((cx - cx0) / L)
        dy_hist.append((cy - cy0) / L)
        ma_hist.append(ma_now)

        if make_video and (step % max(1, int(frame_stride)) == 0):
            frames.append(_render_color_frame(rho_s, ux, uy, rho_s / 3.0, mask, vis_mode, 1.0, 1.0, max(peak_ma, 0.1)))

    skip = min(len(t_hist) // 3, max(0, len(t_hist) - 1))
    return (_save_video(frames, fps=25) if make_video else None), {
        "solver": "Дозвук (LBM D2Q9 — феноменология для Инерциоида)" if motion_mode.startswith("Инерциоид") else "Дозвук (LBM D2Q9 — классика)", "motion_mode": motion_mode, "hull_shape": hull_shape,
        "wave_dir": "+X" if wave_dir > 0 else "−X", "wavelength": wavelength, "amp_frac": amp_frac,
        "freq_hz": freq_hz, "periods": float(phase / (2.0 * math.pi)),
        "steps_done": len(t_hist), "steps_target": steps,
        "blew_up": blew_up, "blowup_step": blowup_step, "blowup_reason": blowup_reason,
        "mean_fx": float(np.mean(fx_hist[skip:])) if fx_hist else 0.0,
        "mean_fy": float(np.mean(fy_hist[skip:])) if fy_hist else 0.0,
        "vx_end": float(vx_hist[-1]) if vx_hist else 0.0,
        "vy_end": float(vy_hist[-1]) if vy_hist else 0.0,
        "dx_L": float(dx_hist[-1]) if dx_hist else 0.0,
        "dy_L": float(dy_hist[-1]) if dy_hist else 0.0,
        "ma_max": float(np.max(ma_hist)) if ma_hist else 0.0,
        "t_arr": np.array(t_hist), "fx_arr": np.array(fx_hist), "fy_arr": np.array(fy_hist),
        "vx_arr": np.array(vx_hist), "vy_arr": np.array(vy_hist),
        "dx_arr": np.array(dx_hist), "dy_arr": np.array(dy_hist), "ma_arr": np.array(ma_hist),
        "unit_v": "яч/шаг", "unit_f": "реш. ед.",
    }


# ===========================================================================
# Solver 2: Classic 2D Compressible Euler FVM (Rusanov, ZERO phenomenology)
# ===========================================================================
GAMMA = 1.4
RHO0_E = 1.0
P0_E = 1.0 / GAMMA


def _p2c(rho, u, v, p):
    return np.stack([rho, rho * u, rho * v, p / (GAMMA - 1.0) + 0.5 * rho * (u * u + v * v)], axis=0)


def _c2p(U, enable_safety=True):
    rho = U[0]
    if enable_safety:
        rho_s = np.maximum(rho, 1e-3)
        u, v = U[1] / rho_s, U[2] / rho_s
        p = np.clip((GAMMA - 1.0) * (U[3] - 0.5 * rho_s * (u * u + v * v)), 1e-3, 80.0 * P0_E)
        return rho_s, u, v, p
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u, v = U[1] / rho, U[2] / rho
        p = (GAMMA - 1.0) * (U[3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


def _rusanov(UL, UR, axis):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rhoL, rhouL, rhovL, EL = UL
        rhoR, rhouR, rhovR, ER = UR
        uL, vL = rhouL / rhoL, rhovL / rhoL
        uR, vR = rhouR / rhoR, rhovR / rhoR
        pL = (GAMMA - 1.0) * (EL - 0.5 * rhoL * (uL * uL + vL * vL))
        pR = (GAMMA - 1.0) * (ER - 0.5 * rhoR * (uR * uR + vR * vR))
        aL = np.sqrt(GAMMA * pL / rhoL)
        aR = np.sqrt(GAMMA * pR / rhoR)
        if axis == 0:
            sm = np.maximum(np.abs(uL) + aL, np.abs(uR) + aR)
            FL = (rhouL, rhouL * uL + pL, rhouL * vL, uL * (EL + pL))
            FR = (rhouR, rhouR * uR + pR, rhouR * vR, uR * (ER + pR))
        else:
            sm = np.maximum(np.abs(vL) + aL, np.abs(vR) + aR)
            FL = (rhovL, rhouL * vL, rhovL * vL + pL, vL * (EL + pL))
            FR = (rhovR, rhouR * vR, rhovR * vR + pR, vR * (ER + pR))
        return np.stack([0.5 * (FL[k] + FR[k]) - 0.5 * sm * (UR[k] - UL[k]) for k in range(4)], axis=0)


def run_euler_classic(
    nx=200, ny=100, steps=1600, motion_mode=MOTION_MODES[0], hull_shape="Сигара",
    free_flight=True, freq_hz=1.0, ma_wall=1.5, wavelength=2.0, amp_frac=0.45,
    asymmetry=8.0, wave_dir=+1, cfl=0.35, enable_safety=True,
    vis_mode=VIS_MODES[0], make_video=True, frame_stride=8,
):
    nx, ny, steps = int(nx), int(ny), int(steps)
    Lx, Ly = 2.0, 1.0
    dx, dy = Lx / nx, Ly / ny
    preset = HULL_PRESETS.get(hull_shape, HULL_PRESETS["Сигара"])
    L = 0.42 * Lx
    half_len = 0.5 * L
    r_max = L * (preset["r_max"] / preset["length"])
    cap_start = preset["cap_start"]

    spd_fac = peak_def_speed_factor(motion_mode, half_len, r_max, wavelength, amp_frac, asymmetry)
    omega_osc = max(float(ma_wall) / spd_fac, 2.0 * math.pi * max(freq_hz, 0.2) * 0.01)

    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    margin = max(10, int(0.06 * nx))
    sponge = np.zeros((nx, ny), dtype=np.float64)
    for idx in range(margin):
        val = ((margin - idx) / margin) ** 2 * 0.25
        sponge[idx, :] = np.maximum(sponge[idx, :], val)
        sponge[-1 - idx, :] = np.maximum(sponge[-1 - idx, :], val)
        sponge[:, idx] = np.maximum(sponge[:, idx], val)
        sponge[:, -1 - idx] = np.maximum(sponge[:, -1 - idx], val)

    U0 = _p2c(np.full((nx, ny), RHO0_E), np.zeros((nx, ny)), np.zeros((nx, ny)), np.full((nx, ny), P0_E))
    U = U0.copy()
    cx0, cy0 = 0.5 * Lx, 0.5 * Ly
    cx, cy, vx, vy, phase, t_norm = cx0, cy0, 0.0, 0.0, 0.0, 0.0

    prev_mask, _, _ = evaluate_body_mask_and_velocity(
        X, Y, cx, cy, half_len, r_max, cap_start,
        motion_mode, phase, omega_osc, wavelength, amp_frac, asymmetry, wave_dir
    )
    body_mass = max(float(np.sum(prev_mask)) * dx * dy * 2.0, 1e-3)

    wall_flip = IsotropicWallImpulseFlip(4, nx, ny)
    t_hist, fx_hist, fy_hist, vx_hist, vy_hist, dx_hist, dy_hist, ma_hist = [], [], [], [], [], [], [], []
    frames = []
    blew_up, blowup_step, blowup_reason = False, None, ""

    for step in range(steps):
        rho, u, v, p = _c2p(U, enable_safety=enable_safety)
        if not enable_safety:
            fl = ~prev_mask
            if not np.all(np.isfinite(U)) or np.any(rho[fl] <= 0.0) or np.any(p[fl] <= 0.0):
                blew_up, blowup_step = True, step
                blowup_reason = (
                    "NaN/Inf" if not np.all(np.isfinite(U))
                    else f"min ρ/ρ₀={float(np.nanmin(rho[fl])):.3g}, min p/p₀={float(np.nanmin(p[fl]/P0_E)):.3g}"
                )
                break

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            a = np.sqrt(GAMMA * p / rho)
            fl = ~prev_mask
            sx = float(np.nanmax(np.abs(u[fl]) + a[fl])) if np.any(fl) else 1.0
            sy = float(np.nanmax(np.abs(v[fl]) + a[fl])) if np.any(fl) else 1.0
            ma_now = float(np.nanmax(np.sqrt(u[fl] ** 2 + v[fl] ** 2) / np.maximum(a[fl], 1e-12))) if np.any(fl) else 0.0

        dt = cfl * min(dx, dy) / max(sx, sy, float(ma_wall) + 1.0, 1e-3)
        if not np.isfinite(dt) or dt <= 0.0:
            blew_up, blowup_step, blowup_reason = True, step, "Некорректный dt"
            break

        phase += omega_osc * dt
        t_norm += dt
        mask, vw_def_x, vw_def_y = evaluate_body_mask_and_velocity(
            X, Y, cx, cy, half_len, r_max, cap_start,
            motion_mode, phase, omega_osc, wavelength, amp_frac, asymmetry, wave_dir
        )

        # Fresh fluid refill from valid neighbor average
        fresh = prev_mask & (~mask)
        if np.any(fresh):
            rn, un, vn, pn, cnt = (np.zeros_like(rho) for _ in range(5))
            for ox, oy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                mnb = np.roll(~prev_mask, (ox, oy), axis=(0, 1))
                rn += np.roll(rho, (ox, oy), axis=(0, 1)) * mnb
                un += np.roll(u, (ox, oy), axis=(0, 1)) * mnb
                vn += np.roll(v, (ox, oy), axis=(0, 1)) * mnb
                pn += np.roll(p, (ox, oy), axis=(0, 1)) * mnb
                cnt += mnb
            hn = fresh & (cnt > 0)
            if np.any(hn):
                rho[hn], p[hn] = rn[hn] / cnt[hn], pn[hn] / cnt[hn]
                u[hn] = 0.5 * (un[hn] / cnt[hn] + vx + vw_def_x[hn])
                v[hn] = 0.5 * (vn[hn] / cnt[hn] + vy + vw_def_y[hn])

        Uw = _p2c(rho, u, v, p)

        # X-faces with moving slip-wall ghost states
        UL_x, UR_x = Uw[:, :-1, :], Uw[:, 1:, :]
        sRx = (~mask[:-1, :]) & mask[1:, :]
        sLx = mask[:-1, :] & (~mask[1:, :])
        if np.any(sRx):
            UR_x = UR_x.copy()
            uwx = vx + vw_def_x[1:, :][sRx]
            UR_x[:, sRx] = _p2c(rho[:-1, :][sRx], 2.0 * uwx - u[:-1, :][sRx], v[:-1, :][sRx], p[:-1, :][sRx])
        if np.any(sLx):
            UL_x = UL_x.copy()
            uwx = vx + vw_def_x[:-1, :][sLx]
            UL_x[:, sLx] = _p2c(rho[1:, :][sLx], 2.0 * uwx - u[1:, :][sLx], v[1:, :][sLx], p[1:, :][sLx])
        Fx = _rusanov(UL_x, UR_x, 0)

        # Y-faces with moving slip-wall ghost states
        UL_y, UR_y = Uw[:, :, :-1], Uw[:, :, 1:]
        sRy = (~mask[:, :-1]) & mask[:, 1:]
        sLy = mask[:, :-1] & (~mask[:, 1:])
        if np.any(sRy):
            UR_y = UR_y.copy()
            uwy = vy + vw_def_y[:, 1:][sRy]
            UR_y[:, sRy] = _p2c(rho[:, :-1][sRy], u[:, :-1][sRy], 2.0 * uwy - v[:, :-1][sRy], p[:, :-1][sRy])
        if np.any(sLy):
            UL_y = UL_y.copy()
            uwy = vy + vw_def_y[:, :-1][sLy]
            UL_y[:, sLy] = _p2c(rho[:, 1:][sLy], u[:, 1:][sLy], 2.0 * uwy - v[:, 1:][sLy], p[:, 1:][sLy])
        Gy = _rusanov(UL_y, UR_y, 1)

        # Shift to body-local grid coordinates (tracks CM + rigid stroke offset)
        is_rigid = motion_mode.startswith("Инерциоид")
        if is_rigid:
            s_val, _, _ = pulse_jerk_stroke(phase, asymmetry)
            amp_len = float(amp_frac) * half_len * 0.65
            dx_off = amp_len * s_val if "X" in motion_mode else 0.0
            dy_off = amp_len * s_val if "X" not in motion_mode else 0.0
        else:
            dx_off, dy_off = 0.0, 0.0
        shift_x = int(round(((cx + dx_off) - cx0) / dx))
        shift_y = int(round(((cy + dy_off) - cy0) / dy))

        # Exact momentum force exerted by fluid on the body
        # + isotropic per-face normal excess-pressure impulse flip
        fx_tot, fy_tot = 0.0, 0.0
        flip_jx_tot, flip_jy_tot = 0.0, 0.0
        if np.any(sRx):
            fx_tot += float(np.sum(Fx[1, sRx])) * dy
            fy_tot += float(np.sum(Fx[2, sRx])) * dy
            if is_rigid:
                ix, iy = np.nonzero(sRx)
                dfx_exc = (Fx[1, sRx] - P0_E) * dy
                dfy_exc = Fx[2, sRx] * dy
                fjx, fjy = wall_flip.update_channel(0, ix, iy, shift_x, shift_y, dfx_exc, dfy_exc, dt)
                flip_jx_tot += fjx
                flip_jy_tot += fjy
        if np.any(sLx):
            fx_tot -= float(np.sum(Fx[1, sLx])) * dy
            fy_tot -= float(np.sum(Fx[2, sLx])) * dy
            if is_rigid:
                ix, iy = np.nonzero(sLx)
                dfx_exc = -(Fx[1, sLx] - P0_E) * dy
                dfy_exc = -Fx[2, sLx] * dy
                fjx, fjy = wall_flip.update_channel(1, ix, iy, shift_x, shift_y, dfx_exc, dfy_exc, dt)
                flip_jx_tot += fjx
                flip_jy_tot += fjy
        if np.any(sRy):
            fx_tot += float(np.sum(Gy[1, sRy])) * dx
            fy_tot += float(np.sum(Gy[2, sRy])) * dx
            if is_rigid:
                ix, iy = np.nonzero(sRy)
                dfx_exc = Gy[1, sRy] * dx
                dfy_exc = (Gy[2, sRy] - P0_E) * dx
                fjx, fjy = wall_flip.update_channel(2, ix, iy, shift_x, shift_y, dfx_exc, dfy_exc, dt)
                flip_jx_tot += fjx
                flip_jy_tot += fjy
        if np.any(sLy):
            fx_tot -= float(np.sum(Gy[1, sLy])) * dx
            fy_tot -= float(np.sum(Gy[2, sLy])) * dx
            if is_rigid:
                ix, iy = np.nonzero(sLy)
                dfx_exc = -Gy[1, sLy] * dx
                dfy_exc = -(Gy[2, sLy] - P0_E) * dx
                fjx, fjy = wall_flip.update_channel(3, ix, iy, shift_x, shift_y, dfx_exc, dfy_exc, dt)
                flip_jx_tot += fjx
                flip_jy_tot += fjy



        U_new = Uw.copy()
        U_new[:, 1:-1, 1:-1] -= dt * (
            (Fx[:, 1:, :] - Fx[:, :-1, :])[:, :, 1:-1] / dx
            + (Gy[:, :, 1:] - Gy[:, :, :-1])[:, 1:-1, :] / dy
        )
        U_new[:, 0, :], U_new[:, -1, :] = U_new[:, 1, :], U_new[:, -2, :]
        U_new[:, :, 0], U_new[:, :, -1] = U_new[:, :, 1], U_new[:, :, -2]
        U_new = U_new * (1.0 - sponge[None, :, :]) + U0 * sponge[None, :, :]
        U_new[:, mask] = U0[:, mask]
        U = U_new
        prev_mask = mask.copy()

        if free_flight:
            vx += (fx_tot * dt + flip_jx_tot) / body_mass
            vy += (fy_tot * dt + flip_jy_tot) / body_mass
            cx += vx * dt
            cy += vy * dt
            padx = half_len + margin * dx + 0.02
            pady = r_max * 2.2 + margin * dy + 0.02
            if cx < padx or cx > Lx - padx:
                vx, cx = 0.0, float(np.clip(cx, padx, Lx - padx))
            if cy < pady or cy > Ly - pady:
                vy, cy = 0.0, float(np.clip(cy, pady, Ly - pady))

        t_hist.append(t_norm)
        fx_hist.append(fx_tot)
        fy_hist.append(fy_tot)
        vx_hist.append(vx)
        vy_hist.append(vy)
        dx_hist.append((cx - cx0) / L)
        dy_hist.append((cy - cy0) / L)
        ma_hist.append(ma_now)

        if make_video and (step % max(1, int(frame_stride)) == 0):
            frames.append(_render_color_frame(rho, u, v, p, mask, vis_mode, dx, dy, max(ma_wall, 0.5)))

    skip = min(len(t_hist) // 3, max(0, len(t_hist) - 1))
    return (_save_video(frames, fps=25) if make_video else None), {
        "solver": "Сверхзвук (2D Euler FVM — феноменология для Инерциоида)" if motion_mode.startswith("Инерциоид") else "Сверхзвук (2D Euler FVM — классика)", "motion_mode": motion_mode, "hull_shape": hull_shape,
        "wave_dir": "+X" if wave_dir > 0 else "−X", "wavelength": wavelength, "amp_frac": amp_frac,
        "freq_hz": freq_hz, "periods": float(phase / (2.0 * math.pi)),
        "steps_done": len(t_hist), "steps_target": steps,
        "blew_up": blew_up, "blowup_step": blowup_step, "blowup_reason": blowup_reason,
        "mean_fx": float(np.mean(fx_hist[skip:])) if fx_hist else 0.0,
        "mean_fy": float(np.mean(fy_hist[skip:])) if fy_hist else 0.0,
        "vx_end": float(vx_hist[-1]) if vx_hist else 0.0,
        "vy_end": float(vy_hist[-1]) if vy_hist else 0.0,
        "dx_L": float(dx_hist[-1]) if dx_hist else 0.0,
        "dy_L": float(dy_hist[-1]) if dy_hist else 0.0,
        "ma_max": float(np.max(ma_hist)) if ma_hist else 0.0,
        "t_arr": np.array(t_hist), "fx_arr": np.array(fx_hist), "fy_arr": np.array(fy_hist),
        "vx_arr": np.array(vx_hist), "vy_arr": np.array(vy_hist),
        "dx_arr": np.array(dx_hist), "dy_arr": np.array(dy_hist), "ma_arr": np.array(ma_hist),
        "unit_v": "Ma", "unit_f": "норм. ед.",
    }


# ===========================================================================
# Gradio UI (Dark Theme + Vibrant Color Fields)
# ===========================================================================
def run_ui(
    solver_choice, motion_mode, hull_shape, free_flight_mode, wave_dir_label,
    nx, steps, frame_stride, freq_hz, peak_ma_lbm, ma_euler, wavelength, amp_frac,
    asymmetry, tau_lbm, cfl_euler, enable_safety, vis_mode
):
    free_flight = free_flight_mode.startswith("Free")
    wave_dir = 1 if "+X" in wave_dir_label else -1

    if solver_choice.startswith("Сверхзвук"):
        video_path, st = run_euler_classic(
            nx=nx, ny=int(nx // 2), steps=steps, motion_mode=motion_mode,
            hull_shape=hull_shape, free_flight=free_flight, freq_hz=freq_hz,
            ma_wall=ma_euler, wavelength=wavelength, amp_frac=amp_frac,
            asymmetry=asymmetry, wave_dir=wave_dir, cfl=cfl_euler,
            enable_safety=enable_safety, vis_mode=vis_mode,
            make_video=True, frame_stride=frame_stride,
        )
        t_lbl = "Норм. время"
    else:
        video_path, st = run_lbm_classic(
            nx=nx, ny=int(nx // 2), steps=steps, motion_mode=motion_mode,
            hull_shape=hull_shape, free_flight=free_flight, freq_hz=freq_hz,
            peak_ma=peak_ma_lbm, wavelength=wavelength, amp_frac=amp_frac,
            asymmetry=asymmetry, wave_dir=wave_dir, tau=tau_lbm,
            enable_safety=enable_safety, vis_mode=vis_mode,
            make_video=True, frame_stride=frame_stride,
        )
        t_lbl = "Время (мс)"

    fig, axes = plt.subplots(4, 1, figsize=(7.0, 9.2), facecolor="#0d111a", sharex=True)
    for ax in axes:
        ax.set_facecolor("#151b28")
        ax.tick_params(colors="#cbd5e1", labelsize=10)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#243044", linewidth=0.6)

    t = st["t_arr"]
    if len(t) > 0:
        axes[0].plot(t, st["fx_arr"], color="#38bdf8", linewidth=1.1, label=f"Fx (ср. {st['mean_fx']:+.5f})")
        axes[0].plot(t, st["fy_arr"], color="#f472b6", linewidth=0.9, alpha=0.85, label=f"Fy (ср. {st['mean_fy']:+.5f})")
        axes[1].plot(t, st["ma_arr"], color="#fb923c", linewidth=1.1, label=f"max Ma ({st['ma_max']:.2f})")
        axes[2].plot(t, st["vx_arr"], color="#34d399", linewidth=1.2, label=f"vx ({st['vx_end']:+.4f} {st['unit_v']})")
        axes[2].plot(t, st["vy_arr"], color="#a78bfa", linewidth=1.0, alpha=0.85, label=f"vy ({st['vy_end']:+.4f})")
        axes[3].plot(t, st["dx_arr"], color="#22d3ee", linewidth=1.4, label=f"Δx / L ({st['dx_L']:+.3f} L)")
        axes[3].plot(t, st["dy_arr"], color="#facc15", linewidth=1.1, alpha=0.85, label=f"Δy / L ({st['dy_L']:+.3f} L)")
        for ax in axes:
            ax.legend(loc="upper right", facecolor="#0d111a", labelcolor="#e2e8f0", fontsize=9.5)
    else:
        axes[0].text(0.5, 0.5, "Взрыв на шаге 0", color="#f87171", ha="center", va="center", transform=ax.transAxes)

    axes[0].set_ylabel(f"Сила ({st['unit_f']})", color="#cbd5e1", fontsize=10.5)
    axes[1].set_ylabel("Ma", color="#cbd5e1", fontsize=10.5)
    axes[2].set_ylabel(f"v ({st['unit_v']})", color="#cbd5e1", fontsize=10.5)
    axes[3].set_ylabel("Дрейф / L", color="#cbd5e1", fontsize=10.5)
    axes[3].set_xlabel(t_lbl, color="#cbd5e1", fontsize=10.5)
    fig.tight_layout(h_pad=0.5)

    status = (
        f"⛔ **ВЗРЫВ НА ШАГЕ {st['blowup_step']}:** {st['blowup_reason']}"
        if st["blew_up"]
        else f"✅ **Завершено ({st['steps_done']} / {st['steps_target']} шагов, {st['periods']:.2f} периодов)**"
    )
    dir_x_txt = "+X (вправо)" if st["dx_L"] > 0.002 else ("−X (влево)" if st["dx_L"] < -0.002 else "≈ 0")
    summary = (
        f"### {st['solver']} — {status}\n"
        f"- **Кинематика:** `{st['motion_mode']}` | корпус: `{st['hull_shape']}` | волна: **{st['wave_dir']}** | λ = **{st['wavelength']:.2f} L** | A = **{int(st['amp_frac']*100)}% r_max**\n"
        f"- **Средняя сила:** `⟨Fx⟩ = {st['mean_fx']:+.6f}` | `⟨Fy⟩ = {st['mean_fy']:+.6f}` ({st['unit_f']})\n"
        f"- **Итоговый дрейф:** `Δx = {st['dx_L']:+.4f} L` (**{dir_x_txt}**) | `Δy = {st['dy_L']:+.4f} L` | `max Ma = {st['ma_max']:.2f}`"
    )
    return video_path, fig, summary


MOBILE_CSS = """
.full-media-box, .full-media-box video, .full-media-box img, .full-media-box .plot-container, .full-media-box > div {
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}
.full-media-box video {
    height: auto !important;
    min-height: 240px !important;
    object-fit: contain !important;
}
"""


def build_demo():
    with gr.Blocks(title="Dual CFD: LBM D2Q9 + Supersonic Euler (Real-Time Flow Direction Flip)", css=MOBILE_CSS) as demo:
        gr.Markdown("## Двойной CFD-симулятор: волновые режимы — классика, Инерциоид — феноменология (dF_exc · J_cell < 0, 0 доп. коэфф.)")
        video_out = gr.Video(
            label="Цветное поле потока (Turbo / Coolwarm / Plasma / Magma / Viridis)",
            elem_classes=["full-media-box"],
        )
        diag_out = gr.Plot(
            label="Силы, число Маха, скорость и дрейф ЦМ",
            elem_classes=["full-media-box"],
        )
        summary_out = gr.Markdown("Выберите солвер и режим колебаний, затем нажмите **ЗАПУСТИТЬ СИМУЛЯЦИЮ**.")

        with gr.Row():
            with gr.Column():
                solver_choice = gr.Radio(
                    ["Дозвук (LBM D2Q9)", "Сверхзвук (2D Euler FVM)"],
                    value="Сверхзвук (2D Euler FVM)",
                    label="Солвер (классика для всех волн; феноменология только для Инерциоида)",
                )
                motion_mode = gr.Dropdown(
                    choices=MOTION_MODES,
                    value=MOTION_MODES[0],
                    label="Режим колебаний (все режимы из МГД + Инерциоид)",
                )
                hull_shape = gr.Radio(list(HULL_PRESETS.keys()), value="Сигара", label="Форма корпуса")
                free_flight_mode = gr.Radio(["Free-Flight", "Tethered"], value="Free-Flight", label="Режим движения")
                wave_dir_label = gr.Radio(["+X (от носа к хвосту)", "−X (обратная волна)"], value="+X (от носа к хвосту)", label="Направление волны")
                vis_mode = gr.Radio(VIS_MODES, value=VIS_MODES[0], label="Цветная палитра поля")
            with gr.Column():
                nx = gr.Slider(120, 280, value=200, step=20, label="Разрешение сетки Nx (сетка 2:1)")
                steps = gr.Slider(400, 4000, value=1600, step=200, label="Шагов симуляции")
                frame_stride = gr.Slider(2, 20, value=8, step=2, label="Шаг кадров видео")
                wavelength = gr.Slider(0.25, 2.0, value=2.0, step=0.05, label="Длина волны λ (в длинах корпуса L)")
                amp_frac = gr.Slider(0.10, 0.70, value=0.45, step=0.05, label="Амплитуда деформации (доля r_max)")
                asymmetry = gr.Slider(0.0, 10.0, value=8.0, step=0.5, label="Асимметрия / резкость (для Медузы и Инерциоида)")
                freq_hz = gr.Slider(0.5, 10.0, value=1.0, step=0.5, label="Частота f (Гц)")
                peak_ma_lbm = gr.Slider(0.05, 0.25, value=0.14, step=0.01, label="[LBM] Пиковое Ma стенки")
                tau_lbm = gr.Slider(0.53, 0.90, value=0.58, step=0.01, label="[LBM] Вязкость (tau)")
                ma_euler = gr.Slider(0.4, 3.0, value=1.5, step=0.1, label="[Euler] Пиковое Ma стенки")
                cfl_euler = gr.Slider(0.15, 0.80, value=0.35, step=0.05, label="[Euler] Число Куранта (CFL)")
                enable_safety = gr.Checkbox(value=True, label="Ограничения от взрыва")

        btn = gr.Button("ЗАПУСТИТЬ СИМУЛЯЦИЮ", variant="primary")
        btn.click(
            run_ui,
            inputs=[
                solver_choice, motion_mode, hull_shape, free_flight_mode, wave_dir_label,
                nx, steps, frame_stride, freq_hz, peak_ma_lbm, ma_euler, wavelength, amp_frac,
                asymmetry, tau_lbm, cfl_euler, enable_safety, vis_mode
            ],
            outputs=[video_out, diag_out, summary_out],
        )
    return demo


demo = build_demo() if HAS_GRADIO else None

if __name__ == "__main__" and HAS_GRADIO:
    demo.launch(server_name="0.0.0.0", server_port=7860)