import math
hbar=1.054571817e-34; c=2.99792458e8; tP=5.391247e-44; MeV=1.602176634e-13
parts={'electron':0.51099895,'muon':105.6583755,'proton':938.27208816,'top':172570.0,'up':2.16}
print("Compton angular phase per Planck tick (rad) and ticks per full rotation:")
for k,m in parts.items():
    w=m*MeV/hbar; ph=w*tP
    print(f"  {k:9s} {ph:.3e} rad/tick   ticks per 2pi: {2*math.pi/ph:.3e}")
print("A1 integer hop delay: speeds c/N; gap between c and c/2. Observed:")
for name,g in [('LHC proton 6.8 TeV',6800/0.938272),('OMG cosmic ray 3.2e20 eV',3.2e20/0.938272e9)]:
    print(f"  {name}: gamma {g:.3e}, 1-v/c {1/(2*g*g):.3e}")
print("A2 bits needed so rounding error relative to the electron's per-tick increment is below eps:")
ph=0.51099895*MeV/hbar*tP
for name,eps in [('electron mass precision ~3e-10',3e-10),('Al+ clock 1e-18 (redshift comparisons)',1e-18),('JILA mm redshift ~1e-19',1e-19),('MICROSCOPE eta 2.7e-15',2.7e-15)]:
    b=math.log2(1/(ph*eps)); print(f"  {name}: b >= {b:.1f} bits (fraction of a radian)")
g=3.2e20/0.938272e9; print(f"  motion accumulator for gamma {g:.1e}: 1-v/c needs b >= {math.log2(2*g*g):.1f} bits")
