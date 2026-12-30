from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

MODEL = "Mbi"
MODEL_LABEL = r"M$_{bi}$"

par = np.array([
    0.08, 0.06, 0.09, 0.17, 0.12, 0.15,
    0.30, 0.20, 2.00, 0.20, 1.60,
    0.23, 0.25, 0.60, 0.20, 0.20, 0.31, 0.30,
    0.73, 2.30, 0.01, 1.00, 1.00, 1.00, 1.00,
    2.00, 0.05, 1.00, 2.92, 1.90, 10.90, 1.00,
    3.00, 0.90, 2.40, 0.70, 5.20, 2.07, 3.30,
    0.90, 0.40, 8.35, 1.94, 12.0, 12.0, 5.0,
    5.0, 12.0, 0.40, 0.26, 0.37, 0.76, 1.21,
    0.20, 0.10, 0.50, 0.10, 0.10, 0.02, 0.02,
    5.0, 7.0, 6.0, 4.0, 1.0, 6.0, 2.0, 6.0,
    3.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.0, 1.0, 0.1, 1.0, 2.0
], dtype=float)

(dx1, dx2, dx3, dx5, dx6, dx7,
 dy1, dy2, dy3, dy4, dy5,
 dz1, dz2, dz3, dz4, dz5, dz6, dz7, dz8,
 pkfx1, pkdx1, pkfz4, pkdz4, pkfz5, pkdz5, pkphz2, pkdphz3,
 V1max, V2max, V3max, V4max, V5max,
 pkt1, pki1, pkt2, pki2, pki21,
 pkt3, pki3, pkt4, pki4, pkt5, pki5,
 a, d, g, h, i,
 pkp1, pkp2, pkp3, pkp4, pkp5,
 pkiz4, pkiz5, pkiz6, pkiz7, pkiz8, pkex2, pkex3,
 b, c, e, f, f1, v, w, p, q, n, m,
 y10, y20, y30, y40, y50,
 mu, KAS, KS, lam, dAS) = par

alpha_AS = 0.40273948
kt6      = 5.24415559
ki6      = 9.96561046
hill1    = 1.35217314
hill2    = 6.75456045

y0 = np.array([
    1.00, 0.06, 0.09, 0.17, 0.12,
    3.50, 5.80, 0.20, 2.00, 0.20,
    1.60, 0.23, 0.25, 0.60, 0.20,
    0.20, 0.31, 0.30, 0.05, 0.10
], dtype=float)

IDX = {name: i for i, name in enumerate(
    ["x1","y3","y4","z6","z7","x5","x6","y5","z8","x7",
     "y1","y2","z1","z2","z3","z4","z5","x2","x3","an"])}


def rhs(t, y):
    (x1, y3, y4, z6, z7,
     x5, x6, y5, z8, x7,
     y1, y2, z1, z2, z3, z4, z5,
     x2, x3, an) = y

    dx1_dt = pkfx1*x7 - pkdx1*x1 - dx1*x1

    y3_dt = V3max*(1+g*(x1/pkt3)**v) / \
            (1+((x2+x3)/pki3)**w*(x1/pkt3)**v+(x1/pkt3)**v) - dy3*y3

    y4_dt = V4max*(1+h*(x1/pkt4)**p) / \
            (1+((x2+x3)/pki4)**q*(x1/pkt4)**p+(x1/pkt4)**p) - dy4*y4

    z6_dt = pkp3*(y3+y30) - pkiz6*z6 - dz6*z6
    z7_dt = pkp4*(y4+y40) - pkiz7*z7 - dz7*z7

    x5_dt = pkiz6*z6 - dx5*x5
    x6_dt = pkiz7*z7 - dx6*x6

    y5_dt = V5max*(1+i*(x6/pkt5)**n)/(1+(x5/pki5)**m+(x6/pkt5)**n) - dy5*y5
    z8_dt = pkp5*(y5+y50) - pkiz8*z8 - dz8*z8
    x7_dt = pkiz8*z8 + pkdx1*x1 - pkfx1*x7 - dx7*x7

    y1_dt = (
        V1max
        * (1 + a * (x1 / pkt1)**b)
        /
        (
            1
            + ((x2 + x3) / pki1)**c * (x1 / pkt1)**b
            + (x1 / pkt1)**b
        )
        *
        (
            1
            -
            (
                lam * KS
                + alpha_AS * (x6 / kt6)**hill1
            )
            /
            (
                KS
                + (x6 / kt6)**hill1
                + (x5 / ki6)**hill2
            )
        )
        - dy1 * y1
    )


    y2_dt = V2max*(1+d*(x1/pkt2)**e) / \
           (1+((x2+x3)/pki2)**f*(x1/pkt2)**e+(x1/pkt2)**e) / \
           (1+(x5/pki21)**f1) - dy2*y2

    z1_dt = pkp2*(y2+y20) + pkdz4*z4 + pkdz5*z5 - pkfz5*z1*z2 - pkfz4*z1*z3 - dz1*z1
    z2_dt = pkp1*(y1+y10) + pkdz5*z5 + pkdphz3*z3 - pkfz5*z1*z2 - pkphz2*z2 - dz2*z2
    z3_dt = pkphz2*z2 + pkdz4*z4 - pkdphz3*z3 - pkfz4*z3*z1 - dz3*z3

    z4_dt = pkfz4*z1*z3 + pkex2*x2 - pkiz4*z4 - pkdz4*z4 - dz4*z4
    z5_dt = pkfz5*z1*z2 + pkex3*x3 - pkiz5*z5 - pkdz5*z5 - dz5*z5

    x2_dt = pkiz4*z4 - pkex2*x2 - dx2*x2
    x3_dt = pkiz5*z5 - pkex3*x3 - dx3*x3

    K1 = 1.0
    K2 = 1.0

    an_dt = (
        (
            lam * KS
            + alpha_AS * (x6 / kt6)**hill1
        )
        /
        (
            KS
            + (x6 / kt6)**hill1
            + (x5 / ki6)**hill2
        )
        * (
            1
            - (
                K1 / a
                + (x1 / pkt1)**b
            )
            / (
                K1
                + (x1 / pkt1)**b
                + K2* ((x2 + x3) / pki1)**c * (x1 / pkt1)**b
            )
        )
        - dAS * an
    )

    return [dx1_dt, y3_dt, y4_dt, z6_dt, z7_dt,
            x5_dt, x6_dt, y5_dt, z8_dt, x7_dt,
            y1_dt, y2_dt, z1_dt, z2_dt, z3_dt,
            z4_dt, z5_dt, x2_dt, x3_dt, an_dt]


TT = 2000
dt = 0.1
sol = solve_ivp(rhs, [0, TT], y0,
                t_eval=np.arange(0, TT+dt, dt),
                method='LSODA', rtol=1e-8, atol=1e-10)
if not sol.success:
    raise RuntimeError(sol.message)

t      = sol.t
per2   = sol.y[IDX["y1"]]
per2as = sol.y[IDX["an"]]


def mean_period(sig, prominence=None):
    mask = t >= 1500
    peaks, _ = find_peaks(sig[mask], distance=int(12/dt), prominence=prominence)
    return np.mean(np.diff(t[mask][peaks])) if len(peaks) > 1 else np.nan


def prominence20(sig):
    return 0.2 * np.ptp(sig[t >= 1500])


period_per2   = mean_period(per2, prominence20(per2))
period_per2as = mean_period(per2as)
if period_per2as < 20:
    period_per2as = mean_period(per2as, prominence20(per2as))

mask_phase = (t >= 1900) & (t <= 1950)
t_per2   = t[mask_phase][np.argmax(per2[mask_phase])]
t_per2as = t[mask_phase][np.argmax(per2as[mask_phase])]

phase_per2   = (t_per2   / period_per2   * 24) % 24
phase_per2as = (t_per2as / period_per2as * 24) % 24
phase_diff   = (phase_per2as - phase_per2 + 12) % 24 - 12

print(f"{MODEL}")
print(f"Period:  Per2 {period_per2:.4f} h,  Per2AS {period_per2as:.4f} h")
print(f"Phase difference (Per2AS - Per2): {phase_diff:+.2f} h")


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.default": "regular",
    "svg.fonttype": "none",
    "axes.linewidth": 0.48,
    "xtick.labelsize": 5, "ytick.labelsize": 5,
    "xtick.major.width": 0.48, "ytick.major.width": 0.48,
    "xtick.major.size": 2.4, "ytick.major.size": 1.8,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.8,
    "figure.dpi": 300, "savefig.dpi": 600,
})
C_PER2, C_PER2AS = "black", "#A63603"

PT = 1 / 72
W, H = 157.0, 106.0
AX_W, AX_H = 93.07, 57.29
fig = plt.figure(figsize=(W*PT, H*PT))
ax1 = fig.add_axes([32/W, 20/H, AX_W/W, AX_H/H])
ax2 = ax1.twinx()

mask_plot = (t >= 1900) & (t <= 2000)
ax1.plot(t[mask_plot], per2[mask_plot],   color=C_PER2,   lw=0.84)
ax2.plot(t[mask_plot], per2as[mask_plot], color=C_PER2AS, lw=0.84)

ax1.set_xlim(1900, 2000)
ax1.set_xticks(range(1900, 2001, 20))
ax1.set_ylim(0.3925, 1.9105)
ax1.set_yticks([0.50, 1.00, 1.50], ["0.50", "1.00", "1.50"])
ax2.set_ylim(0.20227, 0.22975)
ax2.set_yticks([0.21, 0.22], ["0.21", "0.22"])

ax1.set_xlabel("Time (hours)", fontsize=6, labelpad=2)
ax1.set_ylabel(r"$\it{Per2}$ mRNA", fontsize=6.8, labelpad=3, color=C_PER2)
ax2.set_ylabel(r"$\it{Per2AS}$ RNA", fontsize=6.8, labelpad=9, color=C_PER2AS, rotation=270)
ax1.annotate(MODEL_LABEL, (0.5, 1), (0, 15), xycoords="axes fraction",
             textcoords="offset points", ha="center", va="baseline", fontsize=8)
ax1.annotate(f"ΔΦ = {abs(phase_diff):.2f} hours", (0.5, 1), (0, 5), xycoords="axes fraction",
             textcoords="offset points", ha="center", va="baseline", fontsize=8)

out_dir = Path(__file__).resolve().parent / "figures"
out_dir.mkdir(exist_ok=True)
for ext in ("svg", "png"):
    fig.savefig(out_dir / f"Fig6E_{MODEL}.{ext}")
    print("saved", out_dir / f"Fig6E_{MODEL}.{ext}")
plt.show()
