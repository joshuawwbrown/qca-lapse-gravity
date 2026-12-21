// Experiment 1: 2D T layer with a steady / moving sink.
//   mode 0 "wave":      level u (deviation from the ambient level) per cell + current j per link
//                       du/dt = -div j - s ;  dj/dt = -c^2 grad u - gam*j        (telegraph system, T conserved)
//   mode 1 "diffusion": du/dt = D lap u - s                                       (level only)
// Sink: Gaussian (sigma w), drains 1 unit of T per step in total, moves along +x at speed v
//       (motion 1: oscillates, x = x0 + A sin(Om t), as a positive control for radiation).
// Readings of the "pull" on a test body:  level reading g = -grad u (toward lower T, rule 3 linearised)
//                                         current reading g = j   (pull along the T current)
// usage: e1 mode v gam_or_D T [motion A Om] [dumpfile]
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define W 3.0
#define H 14
static int nx, ny; static double *u, *jx, *jy;
#define ID(i,j) ((size_t)(i)*ny+(j))
static double c2 = 0.25;
static double prof[2*H+1][2*H+1]; static int pi0, pj0;
static void mkprof(double xs, double ys){
  pi0 = (int)lround(xs); pj0 = (int)lround(ys); double s = 0;
  for (int a=-H;a<=H;a++) for (int b=-H;b<=H;b++){ double dx=pi0+a-xs, dy=pj0+b-ys; double g=exp(-(dx*dx+dy*dy)/(2*W*W)); prof[a+H][b+H]=g; s+=g; }
  for (int a=-H;a<=H;a++) for (int b=-H;b<=H;b++) prof[a+H][b+H]/=s;
}
static double gxl(int i,int j){ return -(u[ID(i+1,j)]-u[ID(i-1,j)])/2; }   // level reading
static double gyl(int i,int j){ return -(u[ID(i,j+1)]-u[ID(i,j-1)])/2; }
// current reading. j lives at half steps (t-1/2); centre it on time t by averaging with the next half step,
// j(t+1/2) = FA*j(t-1/2) - FB*grad u(t), otherwise a moving sink shows a spurious offset of v/2 cells.
static double FA, FB;
static double jxc(int i,int j){ size_t k=ID(i,j); return 0.5*(jx[k] + FA*jx[k] - FB*(u[ID(i+1,j)]-u[k])); }
static double jyc(int i,int j){ size_t k=ID(i,j); return 0.5*(jy[k] + FA*jy[k] - FB*(u[k+1]-u[k])); }
static double gxc(int i,int j){ return (jxc(i,j)+jxc(i-1,j))/2; }
static double gyc(int i,int j){ return (jyc(i,j)+jyc(i,j-1))/2; }
int main(int argc,char**argv){
  int mode=atoi(argv[1]); double v=atof(argv[2]), gam=atof(argv[3]); int T=atoi(argv[4]);
  int motion = argc>5? atoi(argv[5]):0; double A = argc>6? atof(argv[6]):0, Om = argc>7? atof(argv[7]):0;
  const char*dump = argc>8? argv[8]:NULL;
  double D = gam;                       // mode 1: third argument is D
  int margin = mode==0 ? (int)(0.5*T*0.5)+30 : 260;     // reflections from the walls cannot return within T
  double path = motion==0 ? v*T : 2*A;
  nx = 2*margin + (int)path + 2; ny = 2*margin+1;
  u=calloc((size_t)nx*ny,8); jx=calloc((size_t)nx*ny,8); jy=calloc((size_t)nx*ny,8);
  double x0 = margin + (motion?A:0), ys = margin;
  double fa=(1-gam/2)/(1+gam/2), fb=c2/(1+gam/2);
  FA = mode==0? fa:0; FB = mode==0? fb:D;
  fprintf(stderr,"mode %d v %g gam/D %g T %d grid %d x %d\n",mode,v,gam,T,nx,ny);
  double Ework=0;                        // time-integrated work done by the sink on the field
  for (int t=1;t<=T;t++){
    double tm=t-0.5; double xs = motion==0? x0+v*tm : x0+A*sin(Om*tm);
    mkprof(xs,ys);
    if (mode==0){
      #pragma omp parallel for schedule(static)
      for (int i=0;i<nx-1;i++){ double*ui=u+ID(i,0),*un=u+ID(i+1,0),*jxi=jx+ID(i,0),*jyi=jy+ID(i,0);
        for (int j=0;j<ny-1;j++){ jxi[j]=fa*jxi[j]-fb*(un[j]-ui[j]); jyi[j]=fa*jyi[j]-fb*(ui[j+1]-ui[j]); }
        jxi[ny-1]=fa*jxi[ny-1]-fb*(un[ny-1]-ui[ny-1]); }
      for (int j=0;j<ny-1;j++){ size_t k=ID(nx-1,j); jy[k]=fa*jy[k]-fb*(u[k+1]-u[k]); }
      #pragma omp parallel for schedule(static)
      for (int i=0;i<nx;i++){ double*ui=u+ID(i,0),*jxi=jx+ID(i,0),*jyi=jy+ID(i,0),*jxm= i>0? jx+ID(i-1,0):NULL;
        for (int j=0;j<ny;j++){ double d = (i<nx-1? jxi[j]:0) - (jxm? jxm[j]:0) + (j<ny-1? jyi[j]:0) - (j>0? jyi[j-1]:0); ui[j]-=d; } }
    } else {
      // diffusion: jx,jy hold the link fluxes of this step (so the "current reading" is defined too)
      #pragma omp parallel for schedule(static)
      for (int i=0;i<nx;i++) for (int j=0;j<ny;j++){ size_t k=ID(i,j);
        jx[k] = i<nx-1 ? -D*(u[ID(i+1,j)]-u[k]) : 0; jy[k] = j<ny-1 ? -D*(u[k+1]-u[k]) : 0; }
      #pragma omp parallel for schedule(static)
      for (int i=0;i<nx;i++) for (int j=0;j<ny;j++){ size_t k=ID(i,j);
        u[k] -= jx[k] - (i>0? jx[ID(i-1,j)]:0) + jy[k] - (j>0? jy[k-1]:0); }
    }
    double psrc=0;
    for (int a=-H;a<=H;a++) for (int b=-H;b<=H;b++){ size_t k=ID(pi0+a,pj0+b); psrc -= c2*prof[a+H][b+H]*(u[k]-0.5*prof[a+H][b+H]); u[k]-=prof[a+H][b+H]; }
    Ework += psrc;
    int meas = motion==0 ? (t%(T/6)==0) : (t%(T/12)==0);
    if (meas){
      double xn = motion==0? x0+v*t : x0+A*sin(Om*t); mkprof(xn,ys); int is=(int)lround(xn), js=(int)lround(ys);
      double Fl=0,Fc=0,us=0; for (int a=-H;a<=H;a++) for (int b=-H;b<=H;b++){ double p=prof[a+H][b+H]; Fl+=p*gxl(pi0+a,pj0+b); Fc+=p*gxc(pi0+a,pj0+b); us+=p*u[ID(pi0+a,pj0+b)]; }
      double E=0; 
      #pragma omp parallel for reduction(+:E)
      for (size_t k=0;k<(size_t)nx*ny;k++) E += 0.5*(c2*u[k]*u[k]+jx[k]*jx[k]+jy[k]*jy[k]);
      int R=60; double flux=0;           // outward energy flux c^2 u j.n through a box of half-size R centred on the sink
      for (int b=-R;b<=R;b++){ flux += c2*0.5*(u[ID(is+R,js+b)]+u[ID(is+R+1,js+b)])*jxc(is+R,js+b);
                               flux -= c2*0.5*(u[ID(is-R,js+b)]+u[ID(is-R-1,js+b)])*jxc(is-R-1,js+b);
                               flux += c2*0.5*(u[ID(is+b,js+R)]+u[ID(is+b,js+R+1)])*jyc(is+b,js+R);
                               flux -= c2*0.5*(u[ID(is+b,js-R)]+u[ID(is+b,js-R-1)])*jyc(is+b,js-R-1); }
      printf("t %d xfrac %.3f Fself_level %.6e Fself_cur %.6e u_at_sink %.6e Psrc %.6e Ework %.6e E %.6e boxflux %.6e",t,xn-is,Fl,Fc,us,psrc,Ework,E,flux);
      int ds[3]={20,40,80};
      for (int q=0;q<3;q++){ int d=ds[q];
        printf(" d %d Lahead %.6e Lbehind %.6e Labeam_x %.6e Labeam_y %.6e Cahead %.6e Cbehind %.6e Cabeam_x %.6e Cabeam_y %.6e",d,
          gxl(is+d,js),gxl(is-d,js),gxl(is,js+d),gyl(is,js+d),gxc(is+d,js),gxc(is-d,js),gxc(is,js+d),gyc(is,js+d)); }
      printf("\n"); fflush(stdout);
    }
  }
  if (dump){ int R=150; double xn = motion==0? x0+v*T : x0+A*sin(Om*T); int is=(int)lround(xn), js=(int)lround(ys);
    FILE*f=fopen(dump,"wb"); for (int a=-R;a<=R;a++) for (int b=-R;b<=R;b++){ double r[3]={u[ID(is+a,js+b)],gxc(is+a,js+b),gyc(is+a,js+b)}; fwrite(r,8,3,f);} fclose(f); }
  return 0;
}
