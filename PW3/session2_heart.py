import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
df = pd.read_csv("Heart_disease_cleveland_new.csv")
dis=df.loc[df.target==1,"thalach"]; hea=df.loc[df.target==0,"thalach"]
print("n",len(dis),len(hea))
for n,g in [("disease",dis),("healthy",hea)]:
    print(n,"Shapiro p=",stats.shapiro(g).pvalue)
print("Welch",stats.ttest_ind(dis,hea,equal_var=False))
print("MWU",stats.mannwhitneyu(dis,hea,alternative="two-sided"))
means,sems=[],[]
for n,g in [("disease",dis),("healthy",hea)]:
    m,s=g.mean(),stats.sem(g); ci=stats.t.interval(0.95,len(g)-1,loc=m,scale=s)
    means.append(m); sems.append(s)
    print(f"{n}: mean={m:.2f} SEM={s:.2f} CI=({ci[0]:.2f},{ci[1]:.2f}) sd={g.std():.2f}")
plt.figure(figsize=(5,5))
plt.errorbar(["Disease","Healthy"],means,yerr=[1.96*s for s in sems],fmt="o",capsize=8,markersize=8)
plt.ylabel("thalach"); plt.title("Mean ± 95% CI"); plt.savefig("thalach_means.png",dpi=150)
r,p=stats.pearsonr(df.age,df.thalach); rho,ps=stats.spearmanr(df.age,df.thalach)
print(f"Pearson r={r:.3f} p={p:.3g}; Spearman rho={rho:.3f} p={ps:.3g}")
plt.figure(figsize=(6,5)); plt.scatter(df.age,df.thalach,alpha=.6)
sl,ic,*_=stats.linregress(df.age,df.thalach); xs=np.linspace(df.age.min(),df.age.max(),100)
plt.plot(xs,sl*xs+ic,color="red"); plt.xlabel("age"); plt.ylabel("thalach"); plt.savefig("age_vs_thalach.png",dpi=150)
print("slope",sl)
for col in ["target","sex"]:
    p=df[col].value_counts(normalize=True); H=-(p*np.log2(p)).sum()
    print(col,p.round(3).to_dict(),f"H={H:.3f} bits (max {np.log2(len(p)):.3f})")
