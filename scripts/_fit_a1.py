import numpy as np
v = np.array([0.10,0.30,0.60,0.80]); hz = np.array([5.6,14.1,25.1,29.4])
m,b = np.polyfit(v,hz,1); pred = m*v+b
r2 = 1 - ((hz-pred)**2).sum()/((hz-hz.mean())**2).sum()
print(f"slope={m:.3f} Hz/V  intercept={b:.3f}  R2={r2:.4f}")
for name,frac in [("10",0.10),("25",0.25),("50",0.50),("75",0.75),("90",0.90)]:
    print(f"  {name}% -> {50*frac:.2f} Hz")
