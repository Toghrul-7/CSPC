import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, find_peaks
from analyse import load, bandpass, envelope, A_CUT, B_CUT, VP, VS

os.makedirs("figures", exist_ok=True)
t, Z, N, E = load("data/seismogram_A.csv")
fs = 1 / (t[1] - t[0]); n = len(t)

# 1. record
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 6))
for a, c, nm in zip(ax, (Z, N, E), "ZNE"):
    a.plot(t, c * 1000, lw=0.4); a.set_ylabel(f"{nm} (mm/s)")
ax[-1].set_xlabel("time (s)"); plt.savefig("figures/01_record.png", dpi=150); plt.close()
print("std first 60 s (mm/s):", [round(c[t < 60].std() * 1000, 4) for c in (Z, N, E)])

# 2. spectrum
X = np.fft.fft(Z); f = np.fft.fftfreq(n, 1 / fs); amp = np.abs(X) / n * 2
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(amp); ax[0].set_xlabel("array index")
ax[1].plot(np.fft.fftshift(f), np.fft.fftshift(amp)); ax[1].set_xlabel("frequency (Hz)")
plt.savefig("figures/02a_fft_index_vs_freq.png", dpi=150); plt.close()

def spec(x):
    ff = np.fft.fftfreq(len(x), 1 / fs); aa = np.abs(np.fft.fft(x)) / len(x) * 2
    m = ff > 0; return ff[m], aa[m]
q = t < 60
fq, aq = spec(Z[q]); fa, aa = spec(Z)
plt.figure(); plt.loglog(fq, aq, label="quiet (first 60 s)"); plt.loglog(fa, aa, label="whole record")
plt.axvline(A_CUT, color="k", ls="--"); plt.axvline(B_CUT, color="k", ls="--")
plt.xlabel("frequency (Hz)"); plt.ylabel("amplitude (m/s)"); plt.legend()
plt.savefig("figures/02b_spectra_loglog.png", dpi=150); plt.close()
print("noise peak freq (>0.02 Hz):", fq[fq > 0.02][np.argmax(aq[fq > 0.02])].round(3))

# 3. filter
print("ifft(fft) allclose:", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))
Zf, Nf, Ef = (bandpass(c, fs, A_CUT, B_CUT) for c in (Z, N, E))
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
ax[0].plot(t, Z * 1000, lw=0.4); ax[0].set_ylabel("raw Z (mm/s)")
ax[1].plot(t, (Z - Zf) * 1000, lw=0.4); ax[1].set_ylabel("Z - clean (mm/s)"); ax[1].set_xlabel("time (s)")
plt.savefig("figures/03_removed.png", dpi=150); plt.close()

# 4. envelopes
H = np.sqrt(Nf**2 + Ef**2)
plt.figure(figsize=(9, 4))
for w_s in (0.05, 0.5, 5):
    plt.plot(t, envelope(Zf, int(w_s * fs)) * 1000, lw=0.8, label=f"{w_s} s")
plt.legend(); plt.xlabel("time (s)"); plt.ylabel("envelope Z (mm/s)")
plt.savefig("figures/04_envelopes.png", dpi=150); plt.close()

# 5. arrivals
envZ = envelope(Zf, int(0.5 * fs)); envH = envelope(H, int(0.5 * fs))
tP = t[np.argmax(envZ > 0.05 * envZ.max())]
tS = t[np.argmax((t > tP + 2) & (envH > 0.10 * envH.max()))]
pk, _ = find_peaks(envH, height=0.5 * envH.max(), distance=int(5 * fs))
print("tP, tS:", tP, tS, "| envelope peaks at:", t[pk], "| max at:", t[np.argmax(envH)])
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 6))
for a, c, nm in zip(ax, (Zf, Nf, Ef), "ZNE"):
    a.plot(t, c * 1000, lw=0.4); a.axvline(tP, color="g"); a.axvline(tS, color="r"); a.set_ylabel(f"{nm} (mm/s)")
ax[-1].set_xlabel("time (s)"); plt.savefig("figures/05_arrivals.png", dpi=150); plt.close()

# 6/8 numbers
R = (tS - tP) / (1 / VS - 1 / VP)
print("R:", round(R, 1), "km | origin:", round(tP - R / VP, 2), "s")
pgv = np.max(np.sqrt(N**2 + E**2)) * 100
print("PGV:", round(pgv, 3), "cm/s | M:", round((np.log10(pgv) + np.log10(R) + 1) / 0.55, 2))
print("PGV factor for +1 magnitude unit:", round(10**0.55, 2))

# 7. spectrogram
fs_, ts_, S = spectrogram(Z, fs=fs, nperseg=256)
m = fs_ <= 10
plt.figure(figsize=(9, 4)); plt.pcolormesh(ts_, fs_[m], 10 * np.log10(S[m]), shading="auto")
plt.colorbar(label="dB"); plt.xlabel("time (s)"); plt.ylabel("frequency (Hz)")
plt.savefig("figures/07_spectrogram.png", dpi=150); plt.close()
