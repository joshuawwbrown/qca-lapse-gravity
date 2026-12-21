# Tiny feasibility check: far-field tidal tensor of a Newtonian circular binary in the linear ten-tally model,
# with (a) matter-only source T^{mu nu} = sum m gamma v^mu v^nu delta, (b) the same plus the Newtonian interaction
# stress added to the shape tallies (far zone: integral T^ij += sum m x_(i a_j)).
import numpy as np
m1=m2=1.0; d=200.0                      # separation; G=c=1
M=m1+m2; om=np.sqrt(M/d**3); v=om*d/2
print(f"orbital speed v = {v:.3f} c, GW wavelength = {np.pi/om:.0f}")
def pos(t,s):  # s=+1/-1
    return s*(d/2)*np.array([np.cos(om*t),np.sin(om*t),0.0])
def vel(t,s):
    return s*(d/2)*om*np.array([-np.sin(om*t),np.cos(om*t),0.0])
def acc(t,s):
    return -om**2*pos(t,s)
def hbar(t,n,r,stress):
    H=np.zeros((4,4))
    for s,m in((1,m1),(-1,m2)):
        tr=t-r                      # solve retarded time: tr = t - r + n.x(tr)
        for _ in range(60): tr=t-r+n@pos(tr,s)
        x=pos(tr,s); u=vel(tr,s); g=1/np.sqrt(1-u@u); k=1/(1-n@u)
        V=np.array([1.0,*u])
        H+=4*m*g*np.outer(V,V)*k/r
        if stress:
            a=acc(tr,s); H[1:,1:]+=4*m*0.5*(np.outer(x,a)+np.outer(a,x))/r
    return H
def tidal(t,n,r,stress,dt):
    def comb(tt):
        Hb=hbar(tt,n,r,stress); tr=-Hb[0,0]+np.trace(Hb[1:,1:])
        h00=Hb[0,0]+0.5*tr; h0i=-Hb[0,1:]; hij=Hb[1:,1:]-0.5*np.eye(3)*tr
        return np.outer(n,n)*h00+hij+np.outer(n,h0i)+np.outer(h0i,n)
    return -0.5*(comb(t+dt)-2*comb(t)+comb(t-dt))/dt**2
def shares(n,stress):
    r=1e7; P=2*np.pi/om; ts=np.linspace(0,P,64,endpoint=False); dt=P/400
    n=n/np.linalg.norm(n)
    a=np.cross(n,[0,0,1.0]); 
    if np.linalg.norm(a)<1e-9: a=np.array([1.0,0,0])
    a/=np.linalg.norm(a); b=np.cross(n,a)
    E=np.array([tidal(t,n,r,stress,dt) for t in ts]); E=E-E.mean(0)
    plus=0.5*(np.einsum('i,tij,j',a,E,a)-np.einsum('i,tij,j',b,E,b)); cross=np.einsum('i,tij,j',a,E,b)
    br=0.5*(np.einsum('i,tij,j',a,E,a)+np.einsum('i,tij,j',b,E,b)); lo=np.einsum('i,tij,j',n,E,n)
    va=np.einsum('i,tij,j',n,E,a); vb=np.einsum('i,tij,j',n,E,b)
    tot=(E**2).sum((1,2)).mean()
    tt=(2*plus**2+2*cross**2).mean(); 
    # quadrupole formula TT amplitude: E_TT = -(1/2) d2/dt2 h_TT, h_TT = (2/r) Iddot_TT ; mu d^2 = (m1 m2/M) d^2
    mu=m1*m2/M; hamp=4*mu*d*d*om**2/r     # h_+ amplitude face-on
    return dict(tt_share=tt/tot, breathing=(2*br**2).mean()/tot, longit=(lo**2).mean()/tot, vector=(2*va**2+2*vb**2).mean()/tot,
                tt_rms_over_formula_faceon=np.sqrt(tt)/ (0.5*(2*om)**2*hamp*np.sqrt(2)) )
for name,n in (("face-on (0,0,1)",np.array([0,0,1.0])),("edge-on (1,0,0)",np.array([1.0,0,0])),("oblique (1,1,1)",np.array([1.0,1,1]))):
    for stress in (False,True):
        s=shares(n,stress)
        print(f"{name:18s} {'with interaction stress' if stress else 'matter-only source    '}: TT share {s['tt_share']:.3f}, breathing {s['breathing']:.3f}, longitudinal {s['longit']:.3f}, vector {s['vector']:.3f}; TT rms / face-on quadrupole formula {s['tt_rms_over_formula_faceon']:.3f}")
