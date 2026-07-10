import mne
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from pathlib import Path
from datetime import datetime

plt.style.use('default')
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'

# ============================================================================
# CONFIGURATION
# ============================================================================

gdf_file           = "Chronic Neuropathic Pain EEG data/ID0.gdf"
duration_to_plot   = 50          # seconds
start_time         = 0           # seconds
num_channels       = None        # None = all channels, or e.g. 10
apply_filter       = False       # bandpass 0.5–50 Hz
save_figure        = True
output_dir         = "EEG_Plots"
dpi                = 200

# ============================================================================
# COLOUR PALETTE (saturated, high-contrast colors for a white background)
# ============================================================================

PALETTE = [
    "#0072B2","#D55E00","#009E73","#CC79A7","#6A3D9A",
    "#E69F00","#117733","#AA4499","#332288","#B2182B",
    "#1B7837","#88419D","#B15928","#225EA8","#41AB5D",
    "#DD3497","#6A51A3","#4D4D4D","#993404","#08519C",
]

EEG_BANDS = [
    ("δ", 0,  4,  "#6A3D9A"),
    ("θ", 4,  8,  "#0072B2"),
    ("α", 8,  13, "#009E73"),
    ("β", 13, 30, "#E69F00"),
    ("γ", 30, 50, "#D55E00"),
]

BG_MAIN    = "#FFFFFF"
BG_PANEL   = "#FFFFFF"
BG_ALT     = "#F2F2F2"
CLR_BORDER = "#B0B0B0"
CLR_TEXT   = "#000000"
CLR_DIM    = "#404040"
CLR_ACCENT = "#0072B2"
MONO       = "monospace"

# ============================================================================
# HELPERS
# ============================================================================

def load_raw(path):
    print(f"\nLoading: {path}")
    raw = mne.io.read_raw_gdf(path, preload=True, verbose=False)
    print(f"  ✓ {len(raw.ch_names)} channels · {raw.info['sfreq']:.0f} Hz · "
          f"{raw.times[-1]:.1f} s")
    return raw


def bandpass(raw, lo=0.5, hi=50.0):
    print(f"  Filtering {lo}–{hi} Hz …")
    r = raw.copy()
    r.filter(l_freq=lo, h_freq=hi, verbose=False)
    return r


def crop(raw, t0, dur):
    t1 = min(t0 + dur, raw.times[-1])
    return raw.copy().crop(tmin=t0, tmax=t1)


def channel_color(i):
    return PALETTE[i % len(PALETTE)]


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def savepath(out_dir, dur, nch):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tag = "all" if nch is None else str(nch)
    return str(Path(out_dir) / f"EEG_Dashboard_{dur}s_{tag}ch_{stamp()}.png")


def psd(signal, sfreq):
    freqs = np.fft.rfftfreq(len(signal), 1 / sfreq)
    power = np.abs(np.fft.rfft(signal)) ** 2
    return freqs, power


# ============================================================================
# DRAW HEADER BANNER
# ============================================================================

def draw_header(ax, filename, n_ch, sfreq, duration, filtered):
    ax.set_facecolor(BG_PANEL)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")

    # Left: title
    ax.text(0.015, 0.58, "⚡  EEG ANALYSIS DASHBOARD",
            color=CLR_ACCENT, fontsize=13, fontweight="bold",
            va="center", fontfamily=MONO)

    # Right: metadata chips
    meta = (
        f"File: {Path(filename).name}   │   "
        f"Channels: {n_ch}   │   "
        f"Srate: {sfreq:.0f} Hz   │   "
        f"Duration: {duration:.1f} s   │   "
        f"Filter: {'0.5–50 Hz' if filtered else 'None'}"
    )
    ax.text(0.985, 0.58, meta,
            color=CLR_DIM, fontsize=8.5, va="center", ha="right",
            fontfamily=MONO, fontweight="bold")

    ax.axhline(0.02, color=CLR_ACCENT, lw=1.1, alpha=0.6)


# ============================================================================
# DRAW EEG TRACES (left panel)
# ============================================================================

def draw_traces(axes, data, times, ch_names):
    n = len(ch_names)

    for i, ax in enumerate(axes):
        color = channel_color(i)
        sig   = data[i] * 1e6          # → µV

        ax.plot(times, sig, color=color, lw=0.9, alpha=0.95)
        ax.set_facecolor(BG_ALT if i % 2 == 0 else BG_MAIN)
        ax.set_xlim(times[0], times[-1])

        # y-limits with padding
        lo, hi = sig.min(), sig.max()
        pad = (hi - lo) * 0.15 if hi != lo else 1
        ax.set_ylim(lo - pad, hi + pad)

        # Zero line
        ax.axhline(0, color=CLR_BORDER, lw=0.5, zorder=0)

        # Channel label
        ax.text(0.004, 0.5, ch_names[i],
                transform=ax.transAxes, color=color,
                fontsize=7.5, fontweight="bold", va="center",
                fontfamily=MONO,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_MAIN,
                          edgecolor=color, alpha=0.95, lw=1.1))

        # Y ticks off; clean spines
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

        if i < n - 1:
            ax.set_xticklabels([])
            ax.tick_params(bottom=False)
        else:
            ax.spines["bottom"].set_visible(True)
            ax.spines["bottom"].set_color(CLR_BORDER)
            ax.tick_params(axis="x", colors=CLR_DIM, labelsize=8)
            for label in ax.get_xticklabels():
                label.set_fontweight("bold")
            ax.set_xlabel("Time (seconds)", color=CLR_DIM,
                          fontsize=9, fontfamily=MONO, fontweight="bold")


# ============================================================================
# DRAW INFO PANEL (top-right)
# ============================================================================

def draw_info_panel(ax, filename, n_ch, sfreq, duration, filtered, total_dur):
    ax.set_facecolor(BG_PANEL)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(CLR_BORDER)
        sp.set_linewidth(0.8)

    ax.text(0.5, 0.96, "RECORDING INFO",
            color=CLR_ACCENT, fontsize=8, fontweight="bold",
            ha="center", va="top", fontfamily=MONO)
    ax.axhline(0.88, color=CLR_BORDER, lw=0.6)

    rows = [
        ("Subject",   Path(filename).stem),
        ("Srate",     f"{sfreq:.0f} Hz"),
        ("Channels",  str(n_ch)),
        ("Plotted",   f"{duration:.1f} s"),
        ("Total",     f"{total_dur:.1f} s"),
        ("Filter",    "0.5–50 Hz" if filtered else "None"),
        ("Reference", "Common Avg"),
    ]
    for j, (k, v) in enumerate(rows):
        y = 0.82 - j * 0.115
        ax.text(0.07, y, f"{k}:", color=CLR_DIM, fontsize=7.5,
                fontfamily=MONO, va="center", fontweight="bold")
        ax.text(0.93, y, v, color=CLR_TEXT, fontsize=7.5,
                fontfamily=MONO, ha="right", va="center", fontweight="bold")


# ============================================================================
# DRAW AMPLITUDE BAR CHART (mid-right)
# ============================================================================

def draw_amplitude_panel(ax, data, ch_names):
    n = len(ch_names)
    p2p = (data.max(axis=1) - data.min(axis=1)) * 1e6   # µV
    colors = [channel_color(i) for i in range(n)]

    ax.set_facecolor(BG_PANEL)
    ax.barh(np.arange(n), p2p[::-1],
            color=colors[::-1], height=0.65, alpha=0.9,
            edgecolor=CLR_TEXT, linewidth=0.4)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(ch_names[::-1], fontsize=7, color=CLR_DIM,
                       fontfamily=MONO, fontweight="bold")
    ax.tick_params(axis="x", colors=CLR_DIM, labelsize=7)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")
    ax.set_xlabel("Peak-to-Peak (µV)", color=CLR_DIM, fontsize=7.5,
                  fontfamily=MONO, fontweight="bold")
    ax.set_title("AMPLITUDE", color=CLR_ACCENT, fontsize=8,
                 fontweight="bold", fontfamily=MONO, pad=5)

    mean_p2p = np.mean(p2p)
    ax.axvline(mean_p2p, color="#B15928", lw=1.3, linestyle="--", alpha=0.9)
    ax.text(mean_p2p, n - 0.3, f" μ={mean_p2p:.1f}",
            color="#B15928", fontsize=6.5, fontfamily=MONO, fontweight="bold")

    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_color(CLR_BORDER)


# ============================================================================
# DRAW POWER SPECTRUM (bottom-right)
# ============================================================================

def draw_psd_panel(ax, data, ch_names, sfreq):
    ax.set_facecolor(BG_PANEL)
    ax.set_title("POWER SPECTRUM", color=CLR_ACCENT, fontsize=8,
                 fontweight="bold", fontfamily=MONO, pad=5)

    f_max = min(50, sfreq / 2)
    y_min_global = np.inf

    for i, sig in enumerate(data):
        freqs, power = psd(sig, sfreq)
        mask = (freqs >= 0.5) & (freqs <= f_max)
        y_min_global = min(y_min_global, power[mask].min())
        ax.semilogy(freqs[mask], power[mask],
                    color=channel_color(i), lw=0.8, alpha=0.8)

    # Band shading & labels
    y_top = ax.get_ylim()[1]
    for name, lo, hi, bc in EEG_BANDS:
        if hi > f_max:
            hi = f_max
        if lo >= f_max:
            continue
        ax.axvspan(lo, hi, alpha=0.09, color=bc, zorder=0)
        ax.text((lo + hi) / 2, y_top * 1.5, name,
                color=bc, fontsize=7, ha="center", fontfamily=MONO,
                fontweight="bold")

    ax.set_xlabel("Frequency (Hz)", color=CLR_DIM, fontsize=7.5,
                  fontfamily=MONO, fontweight="bold")
    ax.set_ylabel("Power", color=CLR_DIM, fontsize=7.5,
                  fontfamily=MONO, fontweight="bold")
    ax.tick_params(axis="both", colors=CLR_DIM, labelsize=7)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_color(CLR_BORDER)
    ax.set_xlim(0.5, f_max)


# ============================================================================
# MAIN DASHBOARD BUILDER
# ============================================================================

def build_dashboard(raw, duration, t0, nch_limit, filtered, filename):
    sfreq = raw.info["sfreq"]
    total_dur = raw.times[-1]

    # Crop
    raw_crop = crop(raw, t0, duration)
    data, times = raw_crop.get_data(return_times=True)
    ch_names = list(raw_crop.ch_names)

    # Limit channels
    if nch_limit is not None:
        data     = data[:nch_limit]
        ch_names = ch_names[:nch_limit]
    n_ch = len(ch_names)

    print(f"  Plotting {n_ch} channels over {times[-1]-times[0]:.1f} s …")

    # ── Figure geometry ─────────────────────────────────────────────────────
    FIG_W = 22
    FIG_H = max(10, 1.65 * n_ch + 3)
    fig   = plt.figure(figsize=(FIG_W, FIG_H), facecolor=BG_MAIN)

    # Outer: header (thin) + body
    outer = gridspec.GridSpec(2, 1, figure=fig,
                              height_ratios=[0.045 * (FIG_H / 14), 1],
                              hspace=0.018)

    # Header
    ax_hdr = fig.add_subplot(outer[0])
    draw_header(ax_hdr, filename, n_ch, sfreq, times[-1]-times[0], filtered)

    # Body: traces (left 72%) + side panel (right 28%)
    body = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1],
        width_ratios=[3.2, 1], wspace=0.025
    )

    # ── LEFT: EEG Traces ────────────────────────────────────────────────────
    eeg_gs = gridspec.GridSpecFromSubplotSpec(
        n_ch, 1, subplot_spec=body[0], hspace=0.0
    )
    axes_eeg = [fig.add_subplot(eeg_gs[i]) for i in range(n_ch)]
    draw_traces(axes_eeg, data, times, ch_names)

    # ── RIGHT: Side panels stacked ──────────────────────────────────────────
    side = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=body[1],
        hspace=0.5, height_ratios=[1, 1.6, 1.6]
    )

    ax_info = fig.add_subplot(side[0])
    draw_info_panel(ax_info, filename, n_ch, sfreq,
                    times[-1]-times[0], filtered, total_dur)

    ax_amp = fig.add_subplot(side[1])
    draw_amplitude_panel(ax_amp, data, ch_names)

    ax_psd = fig.add_subplot(side[2])
    draw_psd_panel(ax_psd, data, ch_names, sfreq)

    return fig


if __name__ == "__main__":
    print("\n" + "═"*65)
    print("  EEG ANALYSIS DASHBOARD")
    print("═"*65)

    raw = load_raw(gdf_file)

    if apply_filter:
        raw = bandpass(raw)

    # Clamp requested duration
    actual_dur = min(duration_to_plot, raw.times[-1] - start_time)

    fig = build_dashboard(
        raw       = raw,
        duration  = actual_dur,
        t0        = start_time,
        nch_limit = num_channels,
        filtered  = apply_filter,
        filename  = gdf_file,
    )

    plt.tight_layout(rect=[0, 0, 1, 1])

    if save_figure:
        out = savepath(output_dir, int(actual_dur), num_channels)
        fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor=BG_MAIN)
        print(f"\n  ✓ Saved → {out}")

    plt.show()
    print("\n" + "═"*65 + "\n")