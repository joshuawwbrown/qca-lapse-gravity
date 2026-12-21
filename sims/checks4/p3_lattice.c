// Part 3.  "Ten tallies": ten cell fields hb^{mu nu} (trace-reversed potentials), each obeying the SAME undamped wave rule
// as the scalar T tally,  box hb^{mu nu} = -16 pi T^{mu nu},  on a 3D cubic lattice (c = 1 cell per unit time, dt = 0.5).
//   hb^00 : scalar tally   (source: energy held)             -- already in the model
//   hb^0i : three link tallies (source: momentum held)        -- also the frame-dragging fix
//   hb^ij : six shape tallies  (source: momentum carried across links + stresses)
// Source: a compact lump with prescribed time-dependent second moment M_ij(t) (rotating quadrupole + breathing + the
// other components, all at one frequency), built so that energy and momentum are conserved exactly on the lattice:
//   T^00 = D_i D_j G M_ij(t),  T^0i = -D_j G dM_ij/dt,  T^ij = G d2M_ij/dt2     (D = centred differences, G = Gaussian)
// Outputs: (1) max |d_mu hb^{mu nu}| (the four constraints) against max |d hb|;  (2) all ten fields on 3x3x3 blocks
// round probe points, every step, for the polarisation analysis in p3_analyse.py.
// usage: p3_lattice n steps outfile
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
static int n; static double *h[10], *hp[10];
#define ID(i,j,k) (((size_t)(i)*n+(j))*n+(k))
static const double dt=0.5, W=3.0, om=0.3, tr=40.0;
static const int idx[3][3]={{4,5,6},{5,7,8},{6,8,9}};       // hb^00 = 0, hb^0i = 1..3, hb^ij = 4..9 (xx xy xz yy yz zz)
static double G(double x,double y,double z){ return exp(-(x*x+y*y+z*z)/(2*W*W)); }
static void Mij(double t,double M[3][3]){
  double e = t<=0? 0 : (t<tr? pow(sin(0.5*M_PI*t/tr),4) : 1.0);
  double A=1.0, B=0.8, C=0.6, D=0.5, E=0.7;
  M[0][0]=e*( A*cos(om*t) + B*cos(om*t+0.7));
  M[1][1]=e*(-A*cos(om*t) + B*cos(om*t+0.7));
  M[2][2]=e*( C*sin(om*t) + B*cos(om*t+0.7));
  M[0][1]=M[1][0]=e*A*sin(om*t); M[0][2]=M[2][0]=e*D*cos(om*t+1.1); M[1][2]=M[2][1]=e*E*sin(om*t+2.0);
}
int main(int argc,char**argv){
  n=atoi(argv[1]); int steps=atoi(argv[2]); FILE*fo=fopen(argv[3],"wb");
  size_t M=(size_t)n*n*n; for(int a=0;a<10;a++){ h[a]=calloc(M,8); hp[a]=calloc(M,8); }
  int c0=n/2, hb=26;
  int np=12; int pr[12][3]={{30,0,0},{60,0,0},{0,0,30},{0,0,60},{21,21,0},{42,42,0},{17,17,17},{35,35,35},{10,20,20},{20,40,40},{18,24,0},{36,48,0}};
  int hdr[2]={np,steps}; fwrite(hdr,4,2,fo); fwrite(pr,4,36,fo);
  // precompute G and its centred differences on the source box
  int nb=2*hb+1; size_t B3=(size_t)nb*nb*nb; double *g=malloc(B3*8), *dg[3], *ddg[3][3];
  for(int a=0;a<3;a++){ dg[a]=malloc(B3*8); for(int b=0;b<3;b++) ddg[a][b]=malloc(B3*8); }
  int e[3][3]={{1,0,0},{0,1,0},{0,0,1}};
  for(int i=-hb;i<=hb;i++)for(int j=-hb;j<=hb;j++)for(int k=-hb;k<=hb;k++){ size_t q=((size_t)(i+hb)*nb+(j+hb))*nb+(k+hb);
    g[q]=G(i,j,k);
    for(int a=0;a<3;a++){ dg[a][q]=0.5*(G(i+e[a][0],j+e[a][1],k+e[a][2])-G(i-e[a][0],j-e[a][1],k-e[a][2]));
      for(int b=0;b<3;b++){ ddg[a][b][q]=0.25*( G(i+e[a][0]+e[b][0],j+e[a][1]+e[b][1],k+e[a][2]+e[b][2]) - G(i+e[a][0]-e[b][0],j+e[a][1]-e[b][1],k+e[a][2]-e[b][2])
                                               - G(i-e[a][0]+e[b][0],j-e[a][1]+e[b][1],k-e[a][2]+e[b][2]) + G(i-e[a][0]-e[b][0],j-e[a][1]-e[b][1],k-e[a][2]-e[b][2]) ); } } }
  double *blk=malloc(np*270*8);
  for(int s=0;s<steps;s++){
    double t=(s-4)*dt; double M0[3][3],Mp[3][3],Mm[3][3],Mpp[3][3],Mmm[3][3];
    Mij(t,M0); Mij(t+dt,Mp); Mij(t-dt,Mm); Mij(t+2*dt,Mpp); Mij(t-2*dt,Mmm);
    double d1[3][3],d2[3][3]; for(int a=0;a<3;a++)for(int b=0;b<3;b++){ d1[a][b]=(Mp[a][b]-Mm[a][b])/(2*dt); d2[a][b]=(Mpp[a][b]-2*M0[a][b]+Mmm[a][b])/(4*dt*dt); }
    double cmax=0, dmax=0; int docheck = (s%40==39);
    // new = 2 h - hp + dt^2 (lap h + 16 pi T); written into hp, then swapped
    #pragma omp parallel for schedule(static) reduction(max:cmax,dmax)
    for(int i=1;i<n-1;i++)for(int j=1;j<n-1;j++)for(int k=1;k<n-1;k++){ size_t q=ID(i,j,k);
      double src[10]={0}; int a_=i-c0,b_=j-c0,c_=k-c0;
      if(abs(a_)<=hb&&abs(b_)<=hb&&abs(c_)<=hb){ size_t qq=((size_t)(a_+hb)*nb+(b_+hb))*nb+(c_+hb);
        for(int a=0;a<3;a++)for(int b=0;b<3;b++){ src[0]+=ddg[a][b][qq]*M0[a][b]; src[1+a]-=dg[b][qq]*d1[a][b]; }
        for(int a=0;a<3;a++)for(int b=a;b<3;b++) src[idx[a][b]]=g[qq]*d2[a][b]; }
      double nw[10];
      for(int a=0;a<10;a++){ double*f=h[a]; double lap=f[ID(i+1,j,k)]+f[ID(i-1,j,k)]+f[ID(i,j+1,k)]+f[ID(i,j-1,k)]+f[ID(i,j,k+1)]+f[ID(i,j,k-1)]-6*f[q];
        nw[a]=2*f[q]-hp[a][q]+dt*dt*(lap+16*M_PI*src[a]); }
      if(docheck && abs(a_)<=70&&abs(b_)<=70&&abs(c_)<=70){   // away from the walls (hb = 0 is imposed there)
        // constraints C^nu = d_t hb^{0 nu} + d_j hb^{j nu} at time level s (centred differences)
        double C0=(nw[0]-hp[0][q])/(2*dt) + 0.5*(h[1][ID(i+1,j,k)]-h[1][ID(i-1,j,k)]+h[2][ID(i,j+1,k)]-h[2][ID(i,j-1,k)]+h[3][ID(i,j,k+1)]-h[3][ID(i,j,k-1)]);
        if(fabs(C0)>cmax)cmax=fabs(C0);
        for(int a=0;a<3;a++){ double C=(nw[1+a]-hp[1+a][q])/(2*dt) + 0.5*(h[idx[a][0]][ID(i+1,j,k)]-h[idx[a][0]][ID(i-1,j,k)]+h[idx[a][1]][ID(i,j+1,k)]-h[idx[a][1]][ID(i,j-1,k)]+h[idx[a][2]][ID(i,j,k+1)]-h[idx[a][2]][ID(i,j,k-1)]);
          if(fabs(C)>cmax)cmax=fabs(C); }
        for(int a=0;a<10;a++){ double d=fabs(nw[a]-hp[a][q])/(2*dt); if(d>dmax)dmax=d; }
      }
      for(int a=0;a<10;a++) hp[a][q]=nw[a];
    }
    for(int a=0;a<10;a++){ double*tmp=h[a]; h[a]=hp[a]; hp[a]=tmp; }       // h is now level s+1
    if(docheck) fprintf(stderr,"step %4d (t = %5.1f): max |constraint| = %.3e,  max |d_t hb| = %.3e,  ratio %.1e\n",s,t,cmax,dmax,cmax/dmax);
    // record level s+1 at the probes
    for(int p=0;p<np;p++){ int m=0; for(int a=0;a<10;a++)for(int di=-1;di<=1;di++)for(int dj=-1;dj<=1;dj++)for(int dk=-1;dk<=1;dk++) blk[p*270+m++]=h[a][ID(c0+pr[p][0]+di,c0+pr[p][1]+dj,c0+pr[p][2]+dk)]; }
    fwrite(blk,8,np*270,fo);
  }
  fclose(fo); return 0;
}
