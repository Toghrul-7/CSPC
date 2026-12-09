import os
import numpy as np
import pandas as pd

VP, VS = 6.2, 3.6          # km/s
A_CUT, B_CUT = 0.5, 10.0   # band-pass cut-offs (Hz)
WIN_S = 0.5                # envelope window (s)


def load(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    return t, d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, w):
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def analyse(csv_file):
    t, Z, N, E = load(csv_file)
    fs = 1 / (t[1] - t[0])
    Zf, Nf, Ef = (bandpass(c, fs, A_CUT, B_CUT) for c in (Z, N, E))
    w = int(WIN_S * fs)
    envZ = envelope(Zf, w)
    envH = envelope(np.sqrt(Nf**2 + Ef**2), w)

    tP = t[np.argmax(envZ > 0.05 * envZ.max())]
    after = t > tP + 2
    iS = np.argmax(after & (envH > 0.10 * envH.max()))
    tS = t[iS]
    t_max = t[np.argmax(envH)]           # time of maximum (NOT the arrival)

    R = (tS - tP) / (1 / VS - 1 / VP)
    dR = 1.0 / (1 / VS - 1 / VP)         # change of R for 1 s error in tS
    origin = tP - R / VP

    pgv = np.max(np.sqrt(N**2 + E**2)) * 100      # m/s -> cm/s, raw record
    M = (np.log10(pgv) + np.log10(R) + 1.0) / 0.55

    return {"file": os.path.basename(csv_file), "tP_s": tP, "tS_s": tS,
            "t_max_env_s": t_max, "R_km": R, "dR_per_1s_km": dR,
            "origin_s": origin, "PGV_cm_s": pgv, "M": M}


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    rows = [analyse(f"data/seismogram_{k}.csv") for k in ("A", "B")]
    df = pd.DataFrame(rows)
    print(df.round(3).to_string())
    df.to_csv("results/events.csv", index=False)
