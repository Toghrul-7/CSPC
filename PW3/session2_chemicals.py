import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
df=pd.read_csv("chemicals_cancer.csv"); MAL="malignancy"; POL="pollution_index"
print(df.describe().round(2))
print("--- naive")
for c in ["benzene","cadmium"]:
    r,p=stats.pearsonr(df[c],df[MAL]); print(f"{c}: r={r:.3f} p={p:.3g}")
print("--- pollution vs others")
for c in ["benzene","cadmium",MAL,"age"]:
    print(f"{POL} vs {c}: r={stats.pearsonr(df[POL],df[c])[0]:.3f}")
print("age vs malignancy",stats.pearsonr(df.age,df[MAL])[0])
lo,hi=40,60
sub=df[(df[POL]>lo)&(df[POL]<hi)]; print(f"band {lo}-{hi}, n={len(sub)}")
for c in ["benzene","cadmium"]:
    r,p=stats.pearsonr(sub[c],sub[MAL]); print(f"{c} in band: r={r:.3f} p={p:.3g}")
df["bin"]=pd.qcut(df[POL],5,labels=False)
for b,g in df.groupby("bin"):
    print(f"bin {b} ({g[POL].min():.0f}-{g[POL].max():.0f}): benzene r={stats.pearsonr(g.benzene,g[MAL])[0]:.2f}, cadmium r={stats.pearsonr(g.cadmium,g[MAL])[0]:.2f}")
def res(y,x):
    s,i,*_=stats.linregress(x,y); return y-(s*x+i)
for c in ["benzene","cadmium"]:
    r,p=stats.pearsonr(res(df[c],df[POL]),res(df[MAL],df[POL])); print(f"partial r({c},{MAL}|{POL})={r:.3f} p={p:.3g}")
fig,axes=plt.subplots(2,2,figsize=(10,8))
for j,c in enumerate(["benzene","cadmium"]):
    axes[0,j].scatter(df[c],df[MAL],s=8,alpha=.5); axes[0,j].set_title(f"All patients: {c}")
    axes[1,j].scatter(sub[c],sub[MAL],s=12,alpha=.6); axes[1,j].set_title(f"Pollution {lo}-{hi} only: {c}")
    for i in (0,1): axes[i,j].set_xlabel(c); axes[i,j].set_ylabel(MAL)
plt.tight_layout(); plt.savefig("chemicals_confounding.png",dpi=150)
