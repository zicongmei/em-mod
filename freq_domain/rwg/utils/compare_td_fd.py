#!/usr/bin/env python3
"""Compare time-domain MOD weights against frequency-domain EFIE MoM currents via Fourier transform.

Supports both:
  1. Exact analytical Fourier transform of the time-domain Laguerre expansion
     (`*_weights_laguerre.csv`):
       I_n(t) = (s/2) * sum_{j=0}^{I} u_{n,j} * [phi_j(s*t) - phi_{j+2}(s*t)]
       I_n_tilde(w) = j*w * s^2 / (j*w + s/2)^3 * sum_{j=0}^{I} u_{n,j} * ((j*w - s/2)/(j*w + s/2))^j
  2. Numerical trapezoidal Fourier transform of the reconstructed time-domain waveforms
     (`*_weights_time.csv`):
       I_n_dft(w) = integral_{t_start}^{t_end} I_n(t) * exp(-j*w*t) dt

When the frequency-domain run uses `waveform = unit` (transfer function), the time-domain
spectrum is deconvolved by the analytical excitation spectrum E_inc(w) read from `--td-cfg`
(or explicit `--amplitude`, `--t0`, `--sigma`).
"""

import argparse
import cmath
import math
import re
import sys

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def parse_td_cfg(cfg_path):
    """Extract waveform parameters from a time_domain .cfg file."""
    params = {
        "waveform": "gaussian",
        "amplitude": 1.0,
        "t0": 0.0,
        "sigma": 1e-9,
        "f0": 0.0,
    }
    with open(cfg_path, "r", encoding="utf-8") as fp:
        for raw in fp:
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            k, v = [p.strip() for p in line.split("=", 1)]
            kl = k.lower()
            if kl == "waveform":
                params["waveform"] = v.lower()
            elif kl in ("amplitude", "t0", "sigma", "f0"):
                params[kl] = float(v)
    return params


def excitation_spectrum(freq_hz, waveform, amplitude, t0, sigma, f0=0.0):
    """Analytical Fourier transform int g(t) exp(-j*w*t) dt for time_domain waveforms."""
    w = 2.0 * math.pi * freq_hz
    if waveform == "unit":
        return complex(amplitude, 0.0)
    if waveform == "gaussian":
        # g(t) = A * exp(-0.5 * ((t - t0) / sigma)^2)
        ws = w * sigma
        mag = amplitude * sigma * math.sqrt(2.0 * math.pi) * math.exp(-0.5 * ws * ws)
        return mag * cmath.exp(-1j * w * t0)
    if waveform == "gaussian_deriv":
        # g(t) = A * (-(t-t0)/sigma) * exp(0.5*(1 - ((t-t0)/sigma)^2))
        #      = A * sqrt(e) * sigma * d/dt [exp(-0.5*((t-t0)/sigma)^2)]
        ws = w * sigma
        base = sigma * math.sqrt(2.0 * math.pi) * math.exp(-0.5 * ws * ws)
        return amplitude * math.sqrt(math.e) * sigma * (1j * w) * base * cmath.exp(-1j * w * t0)
    if waveform in ("mod_gaussian", "modulated_gaussian"):
        w0 = 2.0 * math.pi * f0
        p1 = math.exp(-0.5 * ((w - w0) * sigma) ** 2)
        p2 = math.exp(-0.5 * ((w + w0) * sigma) ** 2)
        mag = 0.5 * amplitude * sigma * math.sqrt(2.0 * math.pi) * (p1 + p2)
        return mag * cmath.exp(-1j * w * t0)
    raise ValueError(f"Unsupported waveform '{waveform}' for analytical deconvolution")


def load_fd_csv(path):
    """Load freq_domain weights CSV -> (freqs_hz, I_fd[nf, N])."""
    freqs = None
    rows = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("#"):
                m = re.search(r"freqs_hz=([0-9eE.+\-,]+)", line)
                if m:
                    freqs = [float(x) for x in m.group(1).split(",") if x]
                continue
            if line.startswith("basis_idx"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 9:
                continue
            vals = parts[7:]
            nf = len(vals) // 2
            row = [complex(float(vals[2 * k]), float(vals[2 * k + 1])) for k in range(nf)]
            rows.append(row)
    if freqs is None:
        raise ValueError(f"Missing '# freqs_hz=...' metadata in {path}")
    nf = len(freqs)
    N = len(rows)
    if HAS_NUMPY:
        arr = np.asarray(rows, dtype=np.complex128).T  # shape (nf, N)
        return np.asarray(freqs, dtype=np.float64), arr
    cols = [[rows[n][k] for n in range(N)] for k in range(nf)]
    return freqs, cols


def load_td_laguerre_csv(path):
    """Load time_domain Laguerre weights CSV -> (scale_s, max_deg, U[N, I+1])."""
    scale_s = None
    max_deg = None
    rows = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("#"):
                ms = re.search(r"scale_s=([0-9eE.+\-]+)", line)
                if ms:
                    scale_s = float(ms.group(1))
                md = re.search(r"max_degree=(\d+)", line)
                if md:
                    max_deg = int(md.group(1))
                continue
            if line.startswith("basis_idx"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            rows.append([float(x) for x in parts[7:]])
    if scale_s is None:
        raise ValueError(f"Missing scale_s metadata in {path}")
    if max_deg is None:
        max_deg = len(rows[0]) - 1
    if HAS_NUMPY:
        return scale_s, max_deg, np.asarray(rows, dtype=np.float64)
    return scale_s, max_deg, rows


def td_laguerre_ft(scale_s, U, freqs):
    """Exact analytical Fourier transform of Laguerre basis currents at freqs."""
    if HAS_NUMPY:
        N, deg_cnt = U.shape
        nf = len(freqs)
        W = np.empty((deg_cnt, nf), dtype=np.complex128)
        j_idx = np.arange(deg_cnt, dtype=np.float64)
        for k, f in enumerate(freqs):
            w = 2.0 * math.pi * float(f)
            jw = 1j * w
            denom = jw + 0.5 * scale_s
            z = (jw - 0.5 * scale_s) / denom
            pref = jw * (scale_s * scale_s) / (denom ** 3)
            W[:, k] = pref * (z ** j_idx)
        # (N, deg_cnt) @ (deg_cnt, nf) -> transpose to (nf, N)
        return (U @ W).T
    nf = len(freqs)
    N = len(U)
    deg_cnt = len(U[0])
    out = []
    for f in freqs:
        w = 2.0 * math.pi * float(f)
        jw = 1j * w
        denom = jw + 0.5 * scale_s
        z = (jw - 0.5 * scale_s) / denom
        pref = jw * (scale_s * scale_s) / (denom ** 3)
        weights = [pref * (z ** j) for j in range(deg_cnt)]
        vec = []
        for n in range(N):
            acc = 0j
            row = U[n]
            for j in range(deg_cnt):
                acc += row[j] * weights[j]
            vec.append(acc)
        out.append(vec)
    return out


def td_time_csv_dft(path, freqs):
    """Numerical trapezoidal Fourier transform int I(t) exp(-j*w*t) dt from time CSV."""
    times = []
    rows = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("#") or line.startswith("time_sec"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            times.append(float(parts[0]))
            rows.append([float(x) for x in parts[1:]])
    nt = len(times)
    if nt < 2:
        raise ValueError(f"Need >= 2 time samples in {path}")
    # Trapezoidal integration weights
    tw = [0.0] * nt
    tw[0] = 0.5 * (times[1] - times[0])
    tw[-1] = 0.5 * (times[-1] - times[-2])
    for i in range(1, nt - 1):
        tw[i] = 0.5 * (times[i + 1] - times[i - 1])

    if HAS_NUMPY:
        t_arr = np.asarray(times, dtype=np.float64)
        tw_arr = np.asarray(tw, dtype=np.float64)
        I_mat = np.asarray(rows, dtype=np.float64)  # (nt, N)
        f_arr = np.asarray(freqs, dtype=np.float64)
        # Kernel K[k, i] = tw[i] * exp(-j * 2*pi*f[k] * t[i])
        K = tw_arr[None, :] * np.exp(-1j * (2.0 * math.pi * f_arr[:, None] * t_arr[None, :]))
        return K @ I_mat  # (nf, N)

    N = len(rows[0])
    out = []
    for f in freqs:
        w = 2.0 * math.pi * float(f)
        kern = [tw[i] * cmath.exp(-1j * w * times[i]) for i in range(nt)]
        vec = [0j] * N
        for i in range(nt):
            ki = kern[i]
            ri = rows[i]
            for n in range(N):
                vec[n] += ki * ri[n]
        out.append(vec)
    return out


def rel_l2_metrics(a, b):
    """Compute vector rel_L2, magnitude rel_L2, peak index, and phase diff at peak."""
    if HAS_NUMPY:
        diff = a - b
        num = float(np.linalg.norm(diff))
        den = float(np.linalg.norm(b))
        rel = num / den if den > 0.0 else num
        ma = np.abs(a)
        mb = np.abs(b)
        mrel = float(np.linalg.norm(ma - mb) / np.linalg.norm(mb)) if den > 0.0 else 0.0
        pk = int(np.argmax(mb))
        ph_diff = math.degrees(cmath.phase(a[pk] / b[pk])) if abs(b[pk]) > 0.0 else 0.0
        return rel, mrel, pk, ph_diff, complex(a[pk]), complex(b[pk])

    err2 = 0.0
    ref2 = 0.0
    merr2 = 0.0
    pk = 0
    pk_val = -1.0
    for i, (ai, bi) in enumerate(zip(a, b)):
        d = ai - bi
        err2 += d.real * d.real + d.imag * d.imag
        ref2 += bi.real * bi.real + bi.imag * bi.imag
        am = abs(ai)
        bm = abs(bi)
        merr2 += (am - bm) ** 2
        if bm > pk_val:
            pk_val = bm
            pk = i
    rel = math.sqrt(err2 / ref2) if ref2 > 0.0 else math.sqrt(err2)
    mrel = math.sqrt(merr2 / ref2) if ref2 > 0.0 else math.sqrt(merr2)
    ph_diff = math.degrees(cmath.phase(a[pk] / b[pk])) if abs(b[pk]) > 0.0 else 0.0
    return rel, mrel, pk, ph_diff, a[pk], b[pk]


def main():
    ap = argparse.ArgumentParser(
        description="Compare time-domain MOD and frequency-domain EFIE MoM currents via Fourier transform."
    )
    ap.add_argument("--fd", required=True, help="Frequency-domain CSV (weights_freq.csv)")
    ap.add_argument("--td-laguerre", help="Time-domain Laguerre CSV (weights_laguerre.csv)")
    ap.add_argument("--td-time", help="Optional time-domain sampled CSV (weights_time.csv) for numerical DFT")
    ap.add_argument("--td-cfg", help="Optional time-domain .cfg file to auto-load waveform/amplitude/t0/sigma")
    ap.add_argument("--waveform", default=None, help="TD waveform type (gaussian, gaussian_deriv, mod_gaussian, unit)")
    ap.add_argument("--amplitude", type=float, default=None)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--f0", type=float, default=None)
    ap.add_argument("--fd-waveform", default="unit", choices=["unit", "gaussian"],
                    help="FD excitation weighting (default: unit transfer function)")
    ap.add_argument("--basis-idx", type=int, default=None,
                    help="Optional specific basis index to print detailed complex comparison")
    args = ap.parse_args()

    if not args.td_laguerre and not args.td_time:
        ap.error("Provide at least one of --td-laguerre or --td-time")

    params = {"waveform": "gaussian", "amplitude": 1.0, "t0": 0.0, "sigma": 1e-9, "f0": 0.0}
    if args.td_cfg:
        params.update(parse_td_cfg(args.td_cfg))
    for k in ("waveform", "amplitude", "t0", "sigma", "f0"):
        v = getattr(args, k)
        if v is not None:
            params[k] = v

    freqs, I_fd = load_fd_csv(args.fd)
    nf = len(freqs)
    N = I_fd.shape[1] if HAS_NUMPY else len(I_fd[0])

    print(f"Loaded FD solution: {args.fd} (N={N}, num_freqs={nf})")
    print(f"TD excitation: waveform={params['waveform']}, A={params['amplitude']}, "
          f"t0={params['t0']:.6e} s, sigma={params['sigma']:.6e} s")

    I_td_lag = None
    if args.td_laguerre:
        scale_s, max_deg, U = load_td_laguerre_csv(args.td_laguerre)
        N_td = U.shape[0] if HAS_NUMPY else len(U)
        if N_td != N:
            raise ValueError(f"Basis count mismatch: FD N={N} vs TD Laguerre N={N_td}")
        print(f"Loaded TD Laguerre: {args.td_laguerre} (N={N_td}, I={max_deg}, s={scale_s:.6e})")
        I_td_lag = td_laguerre_ft(scale_s, U, freqs)

    I_td_dft = None
    if args.td_time:
        I_td_dft = td_time_csv_dft(args.td_time, freqs)
        N_t = I_td_dft.shape[1] if HAS_NUMPY else len(I_td_dft[0])
        if N_t != N:
            raise ValueError(f"Basis count mismatch: FD N={N} vs TD Time CSV N={N_t}")
        print(f"Loaded TD Time CSV: {args.td_time} (numerical trapezoidal DFT)")

    # Peak excitation spectrum magnitude (at f -> 0 for Gaussian) for dB reporting
    e0_mag = abs(excitation_spectrum(0.0, params["waveform"], params["amplitude"],
                                     params["t0"], params["sigma"], params["f0"]))

    header = (
        f"{'Freq (MHz)':>10s} | {'E_inc (dB)':>10s} | "
        f"{'LagFT rel_L2':>12s} | {'Mag rel_L2':>10s} | {'PkPhErr(deg)':>12s}"
    )
    if I_td_dft is not None:
        header += f" | {'TimeDFT rel_L2':>14s}"
    header += f" | {'PeakIdx':>7s} | {'|I_fd[pk]|':>11s}"
    print("\n" + header)
    print("-" * len(header))

    for k in range(nf):
        f = float(freqs[k])
        E_w = excitation_spectrum(f, params["waveform"], params["amplitude"],
                                  params["t0"], params["sigma"], params["f0"])
        db = 20.0 * math.log10(abs(E_w) / e0_mag) if (e0_mag > 0.0 and abs(E_w) > 0.0) else -999.0

        fd_vec = I_fd[k]
        # Scale TD FT to match FD waveform convention
        if args.fd_waveform == "unit":
            scale = 1.0 / E_w
        else:
            scale = 1.0

        lag_str = "       n/a  "
        mag_str = "       n/a"
        ph_str = "         n/a"
        pk = 0
        fd_pk_val = 0j

        if I_td_lag is not None:
            td_vec = I_td_lag[k] * scale if HAS_NUMPY else [v * scale for v in I_td_lag[k]]
            rel, mrel, pk, ph_diff, td_pk, fd_pk_val = rel_l2_metrics(td_vec, fd_vec)
            lag_str = f"{rel:12.4e}"
            mag_str = f"{mrel:10.4e}"
            ph_str = f"{ph_diff:+12.4f}"

        dft_part = ""
        if I_td_dft is not None:
            dft_vec = I_td_dft[k] * scale if HAS_NUMPY else [v * scale for v in I_td_dft[k]]
            drel, dmrel, dpk, dph, _, dfd_pk = rel_l2_metrics(dft_vec, fd_vec)
            dft_part = f" | {drel:14.4e}"
            if I_td_lag is None:
                mag_str = f"{dmrel:10.4e}"
                ph_str = f"{dph:+12.4f}"
                pk = dpk
                fd_pk_val = dfd_pk

        print(f"{f * 1e-6:10.3f} | {db:10.2f} | {lag_str} | {mag_str} | {ph_str}{dft_part} | {pk:7d} | {abs(fd_pk_val):11.4e}")

        if args.basis_idx is not None and 0 <= args.basis_idx < N:
            bi = args.basis_idx
            fd_b = complex(fd_vec[bi])
            td_b = complex(I_td_lag[k][bi] * scale) if I_td_lag is not None else 0j
            print(f"    basis[{bi}]: FD=({fd_b.real:+.5e}{fd_b.imag:+.5e}j)  "
                  f"TD_FT=({td_b.real:+.5e}{td_b.imag:+.5e}j)")


if __name__ == "__main__":
    main()
