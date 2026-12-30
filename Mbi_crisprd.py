from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

MODEL = "Mbi_crisprd"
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

alpha_AS = 0.6
kt6      = 6.4037
ki6      = 8.312
hill1    = 3.1756
hill2    = 6.8861

F_X = 0.762
F_AS_LEVELS = (1.0, 0.75, 0.5, 0.25, 0.0)

y0 = np.array([
    1.00, 0.06, 0.09, 0.17, 0.12,
    3.50, 5.80, 0.20, 2.00, 0.20,
    1.60, 0.23, 0.25, 0.60, 0.20,
    0.20, 0.31, 0.30, 0.05, 0.10
], dtype=float)

IDX = {name: i for i, name in enumerate(
    ["x1","y3","y4","z6","z7","x5","x6","y5","z8","x7",
     "y1","y2","z1","z2","z3","z4","z5","x2","x3","an"])}


def rhs(t, y, f_x, f_AS):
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
        f_x
        * V1max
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
            - f_AS * (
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


TT = 3000
dt = 0.1
t = np.arange(0, TT+dt/2, dt)


def simulate(f_x, f_AS):
    sol = solve_ivp(rhs, [0, TT], y0, t_eval=t, args=(f_x, f_AS),
                    method='LSODA', rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)

    x1, per2 = sol.y[IDX["x1"]], sol.y[IDX["y1"]]
    last = np.flatnonzero(t >= TT - 1000)
    peaks, _ = find_peaks(x1[last], prominence=0.001)
    if len(peaks) > 1:
        cycles = slice(last[peaks[0]], last[peaks[-1]])
        period = np.mean(np.diff(t[last[peaks]]))
        per2_peaks = t[last[find_peaks(per2[last], distance=int(12/dt))[0]]]
        t0 = per2_peaks[np.argmin(np.abs(per2_peaks - (TT - 150)))]
    else:
        cycles, period, t0 = slice(last[0], None), np.nan, TT - 150

    out = {"t": t - t0, "period": period}
    for key, name in (("per2", "y1"), ("per2as", "an"), ("bmal1", "y5")):
        sig = sol.y[IDX[name]]
        out[key] = sig
        out[key + "_mean"] = sig[cycles].mean()
        out[key + "_amp"] = np.ptp(sig[cycles])
    return out


control = simulate(1.0, 1.0)
crisprd = {f_AS: simulate(F_X, f_AS) for f_AS in F_AS_LEVELS}
ref = crisprd[F_AS_LEVELS[0]]

print(MODEL)
print(f"Control:              period {control['period']:.2f} h")
print(f"CRISPRd (f_x={F_X:.3f}): period {ref['period']:.2f} h,  "
      f"Per2 amplitude {ref['per2_amp'] / control['per2_amp']:.3f} x control")
for f_AS, r in crisprd.items():
    print(f"  f_AS={f_AS:<4g}  mean Per2AS {(r['per2as_mean'] / control['per2as_mean'] - 1) * 100:+.1f} %,  "
          f"Per2AS amplitude {r['per2as_amp'] / control['per2as_amp']:.3f} x control")


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.default": "regular",
    "svg.fonttype": "none",
    "lines.dash_capstyle": "round",
    "axes.linewidth": 0.47,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 5, "ytick.labelsize": 5,
    "xtick.major.width": 0.28, "ytick.major.width": 0.28,
    "xtick.major.size": 2.2, "ytick.major.size": 1.9,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.8,
    "figure.dpi": 300, "savefig.dpi": 600,
})
C_PER2, C_PER2AS, C_BMAL1 = "black", "#A73504", "#0C26F5"
RAMP = dict(zip(F_AS_LEVELS, ["#C75A2A", "#D16D42", "#DA805C", "#E39375", "#EBA68E"]))
DASH = (0, (2, 3))

PT = 1 / 72
W, H = 142.0, 272.0
AX_W, AX_H = 67.8, 62.8
fig = plt.figure(figsize=(W*PT, H*PT))
axes = [fig.add_axes([32/W, bottom/H, AX_W/W, AX_H/H]) for bottom in (181, 103.2, 25.4)]


def draw(ax, run, key, **style):
    window = (run["t"] >= -12) & (run["t"] <= 48)
    ax.plot(run["t"][window], run[key][window] / control[key + "_mean"], **style)


draw(axes[0], control, "per2", color=C_PER2, lw=1.0)
draw(axes[1], control, "per2as", color=C_PER2AS, lw=1.0, zorder=3)
draw(axes[2], control, "bmal1", color=C_BMAL1, lw=1.0)
draw(axes[0], ref, "per2", color=C_PER2, lw=1.1, ls=DASH)
for f_AS, r in crisprd.items():
    draw(axes[1], r, "per2as", color=RAMP[f_AS], lw=1.1, ls=DASH)
draw(axes[2], ref, "bmal1", color=C_BMAL1, lw=1.1, ls=DASH)

axes[0].set_ylim(0, 1.727)
axes[0].set_yticks([0, 0.5, 1.0, 1.5], ["0.0", "0.5", "1.0", "1.5"])
axes[1].set_ylim(0.781, 1.195)
axes[1].set_yticks([0.8, 0.9, 1.0, 1.1], ["0.8", "0.9", "1.0", "1.1"])
axes[2].set_ylim(0, 2.605)
axes[2].set_yticks([0, 1, 2], ["0", "1", "2"])
for ax, name in zip(axes, ("Per2", "Per2AS", "Bmal1")):
    ax.set_xlim(-12, 48)
    ax.set_xticks([0, 24, 48])
    ax.set_ylabel(rf"$\it{{{name}}}$", fontsize=8)
    ax.yaxis.set_label_coords(-17/AX_W, 0.5)
axes[2].set_xlabel(r"Time relative to $\it{Per2}$ mRNA peak (hours)", fontsize=6, labelpad=3)

fig.text((32 + AX_W/2)/W, 262/H, MODEL_LABEL, ha="center", va="center", fontsize=9)
fig.legend(handles=[Line2D([], [], color="black", lw=1.0, label=r"$\it{f_{x}}$ = 1"),
                    Line2D([], [], color="black", lw=1.1, ls=DASH, label=rf"$\it{{f_{{x}}}}$ = {F_X:.3f}")],
           loc="center", bbox_to_anchor=((32 + AX_W/2)/W, 251/H), ncol=2, frameon=False,
           fontsize=5.5, handlelength=2.0, columnspacing=1.0, handletextpad=0.5)

levels = sorted(F_AS_LEVELS)
cax = fig.add_axes([(32 + AX_W + 18)/W, 95/H, 4/W, 79.2/H])
cbar = fig.colorbar(ScalarMappable(BoundaryNorm(np.arange(-0.125, 1.2, 0.25), len(levels)),
                                   ListedColormap([RAMP[level] for level in levels])),
                    cax=cax, ticks=levels)
cbar.ax.set_yticklabels([f"{level:g}" for level in levels])
cbar.ax.tick_params(width=0.48, length=1.9)
cbar.minorticks_off()
cbar.outline.set_linewidth(0.33)
cax.set_ylabel(r"$\it{f_{AS}}$", fontsize=8)
cax.yaxis.set_label_position("left")

out_dir = Path(__file__).resolve().parent / "figures"
out_dir.mkdir(exist_ok=True)
for ext in ("svg", "png"):
    fig.savefig(out_dir / f"{MODEL}.{ext}")
    print("saved", out_dir / f"{MODEL}.{ext}")
plt.show()
