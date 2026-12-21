// Part 1d.  The undamped T layer on a 3D cubic lattice: level u per cell (deviation from ambient), current j per link.
//      du/dt = -div j - s ,   dj/dt = -c^2 grad u          (T conserved; c = 0.5 cell/step)
//   test A: static sink (Gaussian, total S = 1/step, switched on smoothly).  After the switch-on front has passed:
//           level deviation, radial current x 4 pi r^2 / S, and the running tally N = sum over time of u, against -S/(4 pi c^2 r).
//   test B: two sink lumps on a ring, rotating at 0.3c (sense +1 or -1).  Discrete curl of j on every plaquette, and the
//           (a velocity-dependent, frame-dragging pull needs a field with circulation; a pure gradient has none).
// usage: p1d mode(A|B) n steps [sense]
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
static int n; static double *u,*jx,*jy,*jz,*N;
#define ID(i,j,k) (((size_t)(i)*n+(j))*n+(k))
static const double c2=0.25;
static void addsink(double xs,double ys,double zs,double amp,double w){
  int h=(int)(4*w)+1; int i0=(int)lround(xs), j0=(int)lround(ys), k0=(int)lround(zs); double tot=0;
  for(int a=-h;a<=h;a++)for(int b=-h;b<=h;b++)for(int c=-h;c<=h;c++){ double dx=i0+a-xs,dy=j0+b-ys,dz=k0+c-zs; tot+=exp(-(dx*dx+dy*dy+dz*dz)/(2*w*w)); }
  for(int a=-h;a<=h;a++)for(int b=-h;b<=h;b++)for(int c=-h;c<=h;c++){ double dx=i0+a-xs,dy=j0+b-ys,dz=k0+c-zs; u[ID(i0+a,j0+b,k0+c)]-=amp*exp(-(dx*dx+dy*dy+dz*dz)/(2*w*w))/tot; }
}
static void step(void){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<n-1;i++)for(int j=0;j<n-1;j++)for(int k=0;k<n-1;k++){ size_t q=ID(i,j,k);
    jx[q]-=c2*(u[ID(i+1,j,k)]-u[q]); jy[q]-=c2*(u[ID(i,j+1,k)]-u[q]); jz[q]-=c2*(u[ID(i,j,k+1)]-u[q]); }
  #pragma omp parallel for schedule(static)
  for(int i=1;i<n-1;i++)for(int j=1;j<n-1;j++)for(int k=1;k<n-1;k++){ size_t q=ID(i,j,k);
    u[q]-= jx[q]-jx[ID(i-1,j,k)] + jy[q]-jy[ID(i,j-1,k)] + jz[q]-jz[ID(i,j,k-1)]; }
}
int main(int argc,char**argv){
  char mode=argv[1][0]; n=atoi(argv[2]); int T=atoi(argv[3]); int sense= argc>4? atoi(argv[4]):1;
  size_t M=(size_t)n*n*n; u=calloc(M,8); jx=calloc(M,8); jy=calloc(M,8); jz=calloc(M,8); N=calloc(M,8);
  int c0=n/2; double S=1.0;
  if(mode=='A'){
    int ramp=40;
    for(int t=1;t<=T;t++){
      step(); double amp = t<ramp? S*0.5*(1-cos(M_PI*t/ramp)) : S; addsink(c0,c0,c0,amp,2.0);
      #pragma omp parallel for
      for(size_t q=0;q<M;q++) N[q]+=u[q];
      if(t==T){
        printf("static sink, step %d (front at r = %.0f cells; box half-size %d)\n",t,0.5*t,n/2);
        printf("   r    level deviation / [S/(4 pi c^2 r)]    radial current x 4 pi r^2 / S    tally N x 4 pi c^2 r / S\n");
        int dirs[6][3]={{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,1,1},{2,1,0}};
        for(int r=8;r<=32;r+=8){
          double su=0,sj=0,sN=0; int cnt=0;
          for(int d=0;d<6;d++){ double nd=sqrt(dirs[d][0]*dirs[d][0]+dirs[d][1]*dirs[d][1]+dirs[d][2]*dirs[d][2]);
            int a=(int)lround(r*dirs[d][0]/nd), b=(int)lround(r*dirs[d][1]/nd), c=(int)lround(r*dirs[d][2]/nd); double rr=sqrt(a*a+b*b+c*c);
            size_t q=ID(c0+a,c0+b,c0+c);
            double Jx=0.5*(jx[q]+jx[ID(c0+a-1,c0+b,c0+c)]), Jy=0.5*(jy[q]+jy[ID(c0+a,c0+b-1,c0+c)]), Jz=0.5*(jz[q]+jz[ID(c0+a,c0+b,c0+c-1)]);
            double jr=(Jx*a+Jy*b+Jz*c)/rr;
            su+=u[q]/(S/(4*M_PI*c2*rr)); sj+=jr*4*M_PI*rr*rr/S; sN+=N[q]*4*M_PI*c2*rr/S; cnt++; }
          printf("  %3d        %+.2e                          %+.5f                        %+.5f\n",r,su/cnt,sj/cnt,sN/cnt);
        }
      }
    }
  } else {
    double R=6.0, v=0.3*0.5, Om=sense*v/R; int navg=0; double *ax=calloc(M,8),*ay=calloc(M,8),*az=calloc(M,8);
    for(int t=1;t<=T;t++){
      step(); double ph=Om*(t-0.5); double amp= t<40? 0.5*(1-cos(M_PI*t/40)) : 1.0;
      addsink(c0+R*cos(ph),c0+R*sin(ph),c0,0.7*amp,1.5); addsink(c0-R*cos(ph),c0-R*sin(ph),c0,0.3*amp,1.5);
      if(t>T/2){ navg++;
        #pragma omp parallel for
        for(size_t q=0;q<M;q++){ ax[q]+=jx[q]; ay[q]+=jy[q]; az[q]+=jz[q]; } }
    }
    double mc=0,mj=0;
    for(int i=1;i<n-2;i++)for(int j=1;j<n-2;j++)for(int k=1;k<n-2;k++){ size_t q=ID(i,j,k);
      double cz=jx[q]+jy[ID(i+1,j,k)]-jx[ID(i,j+1,k)]-jy[q], cx=jy[q]+jz[ID(i,j+1,k)]-jy[ID(i,j,k+1)]-jz[q], cy=jz[q]+jx[ID(i,j,k+1)]-jz[ID(i+1,j,k)]-jx[q];
      double m=fabs(cx); if(fabs(cy)>m)m=fabs(cy); if(fabs(cz)>m)m=fabs(cz); if(m>mc)mc=m;
      double a=fabs(jx[q]); if(a>mj)mj=a; }
    printf("rotating lumps, sense %+d, step %d: largest |circulation of j round a plaquette| = %.2e;  largest |j| = %.2e\n",sense,T,mc,mj);
  }
  return 0;
}
