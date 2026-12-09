import pandas as pd

df = pd.read_csv("results/events.csv")
lines = []
for _, r in df.iterrows():
    lines.append(
        f"{r['file']}: P wave at {r['tP_s']:.2f} s, S wave at {r['tS_s']:.2f} s. "
        f"Distance {r['R_km']:.1f} km, origin time {r['origin_s']:.2f} s. "
        f"Peak ground velocity {r['PGV_cm_s']:.3f} cm/s, magnitude M = {r['M']:.2f}.")
closer = df.loc[df["R_km"].idxmin(), "file"]
stronger = df.loc[df["M"].idxmax(), "file"]
lines.append("")
lines.append(f"Closer earthquake: {closer}.")
lines.append(f"Stronger earthquake: {stronger}.")
text = "\n".join(lines)
print(text)
with open("results/report.txt", "w") as fh:
    fh.write(text + "\n")
