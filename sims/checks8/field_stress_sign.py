# tiny check: integral of Newtonian field stress (cross term) for two Gaussian lumps on a lattice
# t_ij = s/(4 pi) (d_i phi d_j phi - 1/2 delta_ij |grad phi|^2);  virial needs  Int t_ij = sum m x_(i a_j) = -F d n_i n_j
import numpy as np
from scipy.special import erf
W=3.0; d=20.0; m1=m2=1.0
def phi(X,Y,Z,x0,m):
    r=np.sqrt((X-x0)**2+Y**2+Z**2)+1e-12
    return -m*erf(r/(np.sqrt(2)*W))/r
Fd = None
# force between two Gaussians: U=-m1m2 erf(d/(2W))/d
h=1e-4; U=lambda s:-m1*m2*erf(s/(2*W))/s; F=(U(d+h)-U(d-h))/(2*h); print("F*d =",F*d," point value m1m2/d =",m1*m2/d)
for L in (30,50,80,110):
    ax=np.arange(-L,L+1,dtype=float); X,Y,Z=np.meshgrid(ax,ax,ax,indexing='ij')
    p1=phi(X,Y,Z,+d/2,m1); p2=phi(X,Y,Z,-d/2,m2)
    g1=np.gradient(p1); g2=np.gradient(p2)
    dot=sum(a*b for a,b in zip(g1,g2))
    txx=(2*g1[0]*g2[0]-dot).sum()/(4*np.pi); tyy=(2*g1[1]*g2[1]-dot).sum()/(4*np.pi); tzz=(2*g1[2]*g2[2]-dot).sum()/(4*np.pi)
    print(f"L={L:4d} (box/d={2*L/d:.0f}): Int t_xx={txx:+.5f} t_yy={tyy:+.5f} t_zz={tzz:+.5f} (plus sign);  needed xx: {-F*d:+.5f}, yy=zz=0;  xx-yy ratio to needed {(txx-tyy)/(-F*d):.4f}")
