// Part 2 (fix a): e2_jam.c of the previous round plus a fourth reading of the bookkeeping, "debt":
//     mode 3 debt : every held packet is billed c units on every update of its cell, funded or not.  What the cell cannot
//                   pay is kept as debt: its T level goes negative (signed whole units).  Sharing is unchanged (a cell hands
//                   D x difference to any neighbour that has less), so debt drains outward until inflowing T cancels it.
//                   Packets tick only on what the cell could actually pay (m = min(n, max(T,0)/c)); hops still need the
//                   receiver to afford its whole inbox plus the newcomer, so a cell in debt accepts nothing.
//                   The nudge reads ln(max(T,0)+1).
// Everything else (modes 0-2, feed, measurements) is the previous program.  Extra output column: total debt.
// Experiment 2: packet layer on a whole-unit T layer, with the waiting rule.  No per-cell cap on inbox depth.
// No central clock: cells are updated one at a time in random order ("sweep" = N*N random picks).
// A cell's update is "share first, compute second":
//   share  : for each neighbour with less T, hand over D*(difference) units (whole units, stochastic rounding).
//            T flows through empty cells too.  The outer boundary is a reservoir held at T0 (T poured in from outside).
//   compute: each held packet costs c units per update (rule 1: spending ~ what the cell holds).  If the cell cannot
//            pay for all of them it processes as many as it can afford, chosen at random; the rest do not tick.
//            A processed packet is nudged toward lower ln(T+1) of the neighbours (rule 3), advances its movement
//            timer, and when the timer says "hop" tries to hand itself to the neighbour (hop cost ch, paid by sender).
//   waiting rule (rule 2), three readings:
//     mode 0 literal : the hop is refused if the neighbour holds zero T at that moment
//     mode 1 fund    : as 0, but the sender may give one of its own units to a zero-T neighbour and then hop
//     mode 2 afford  : the hop is refused unless the neighbour can pay for its whole inbox plus the newcomer
// usage: e2 N T0 D c ch kappa feed sweeps mode seed cloudN outprefix [feed_stop_sweep] [v0]
// Fed packets are released at rest, uniformly over a central disk of radius Rd (default 30 cells), and move by rule 3.
// (Rd = 0: released on a ring at 0.75 of the box radius with inward speed v0.)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
static uint64_t rs;
static inline uint64_t rnd(void){ rs^=rs>>12; rs^=rs<<25; rs^=rs>>27; return rs*2685821657736338717ULL; }
static inline double rf(void){ return (rnd()>>11)*(1.0/9007199254740992.0); }
static int N, T0, mode, c, ch; static double D, kappa;
static int *T, *nc, *cap, **pl;
static int *pcell, *ppos; static float *vx,*vy,*ax,*ay,*rmin,*rex; static unsigned char *pblk, *alive;
static int P=0, Pmax; static double cx0;
static double *lnT; 
static long long burn=0, inflow=0, hops=0, blk_zero=0, blk_src=0, exits=0, exits_blk=0, processed=0, wanted=0;
static int maxdepth_ever=0; static long long rejected=0;
static inline double LN(int t){ if (t<0) t=0; return t<65536? lnT[t] : log(t+1.0); }
static void add(int p,int k){ if (nc[k]==cap[k]){ cap[k]=cap[k]? cap[k]*2:4; pl[k]=realloc(pl[k],cap[k]*sizeof(int)); } pl[k][nc[k]]=p; ppos[p]=nc[k]; pcell[p]=k; nc[k]++; if(nc[k]>maxdepth_ever) maxdepth_ever=nc[k]; }
static void del(int p){ int k=pcell[p], i=ppos[p], last=pl[k][nc[k]-1]; pl[k][i]=last; ppos[last]=i; nc[k]--; }
static inline int isb(int k){ int x=k%N,y=k/N; return x==0||y==0||x==N-1||y==N-1; }
static inline double rad(int k){ double x=k%N-cx0, y=k/N-cx0; return sqrt(x*x+y*y); }
static int handoff(int i,int k){
  if (T[i]<ch){ blk_src++; return 0; }
  if (mode==0){ if (T[k]<=0){ blk_zero++; return 0; } }
  else if (mode==1){ if (T[k]<=0){ if (T[i]<ch+1){ blk_zero++; return 0; } T[i]--; T[k]++; } }
  else { if (T[k] < c*(nc[k]+1)){ blk_zero++; return 0; } }      // modes 2 and 3
  T[i]-=ch; burn+=ch; hops++; return 1;
}
static void process(int p){
  int i=pcell[p];
  double gx=0.5*(LN(T[i-1])-LN(T[i+1])), gy=0.5*(LN(T[i-N])-LN(T[i+N]));
  double a=vx[p]+kappa*gx, b=vy[p]+kappa*gy, s=sqrt(a*a+b*b); if (s>1){ a/=s; b/=s; }
  vx[p]=a; vy[p]=b; ax[p]+=a; ay[p]+=b;
  for (int pass=0; pass<2; pass++){
    int usex = (pass==0) == (fabsf(ax[p])>=fabsf(ay[p]));
    float *acc = usex? &ax[p] : &ay[p];
    if (fabsf(*acc)<1) continue;
    int dir = *acc>0? 1:-1; int k = i + dir*(usex?1:N);
    if (handoff(i,k)){
      *acc -= dir; del(p);
      if (isb(k)){ alive[p]=0; exits++; if (pblk[p]) exits_blk++; return; }
      add(p,k); double r=rad(k); if (r<rmin[p]) rmin[p]=r; if (r-rmin[p]>rex[p]) rex[p]=r-rmin[p];
      return;                          // one hop per processing
    } else { *acc = dir; pblk[p]=1; }
  }
}
static int *tmp;
static void update(int i){
  int x=i%N, y=i/N;
  if (x==0||y==0||x==N-1||y==N-1){ inflow += T0-T[i]; T[i]=T0; }
  int nb[4]={i-1,i+1,i-N,i+N}; int ok[4]={x>0,x<N-1,y>0,y<N-1}; int st=rnd()&3;
  for (int q=0;q<4;q++){ int j=(q+st)&3; if(!ok[j]) continue; int k=nb[j]; int d=T[i]-T[k]; if (d>0){ double g=D*d; int gi=(int)g; if (rf()<g-gi) gi++; T[i]-=gi; T[k]+=gi; } }
  if (x==0||y==0||x==N-1||y==N-1) return;
  int n=nc[i]; if (!n) return;
  int m = T[i]>0? T[i]/c : 0; if (m>n) m=n; wanted+=n; processed+=m;
  if (mode==3){ T[i]-=n*c; burn+=(long long)n*c; }       // billed for everything held; the unpaid part is debt
  else { T[i]-=m*c; burn+=(long long)m*c; }
  for (int q=0;q<m;q++){ int r=q+(int)(rnd()%(uint64_t)(n-q)); int a=pl[i][q], b=pl[i][r]; pl[i][q]=b; ppos[b]=q; pl[i][r]=a; ppos[a]=r; tmp[q]=b; }
  for (int q=0;q<m;q++) process(tmp[q]);
}
static int newp(int k,double a,double b){ int p=P++; alive[p]=1; vx[p]=a; vy[p]=b; ax[p]=ay[p]=0; pblk[p]=0; rex[p]=0; add(p,k); rmin[p]=rad(k); return p; }
int main(int argc,char**argv){
  N=atoi(argv[1]); T0=atoi(argv[2]); D=atof(argv[3]); c=atoi(argv[4]); ch=atoi(argv[5]); kappa=atof(argv[6]);
  double feed=atof(argv[7]); int sweeps=atoi(argv[8]); mode=atoi(argv[9]); rs=88172645463325252ULL+atoll(argv[10])*7919; int cloudN=atoi(argv[11]); const char*pre=argv[12];
  int feed_stop = argc>13? atoi(argv[13]) : sweeps;          // stop feeding after this sweep
  double v0 = argc>14? atof(argv[14]) : 0.0;                // inward launch speed of ring-fed packets
  double Rd = argc>15? atof(argv[15]) : 30.0;               // Rd > 0: fed packets are released at rest, uniformly in a disk of radius Rd; Rd = 0: on the ring
  int NN=N*N; cx0=(N-1)/2.0; double R=cx0;
  Pmax=(int)(feed*sweeps)+cloudN+1000;
  T=malloc(NN*sizeof(int)); nc=calloc(NN,sizeof(int)); cap=calloc(NN,sizeof(int)); pl=calloc(NN,sizeof(int*));
  pcell=malloc(Pmax*sizeof(int)); ppos=malloc(Pmax*sizeof(int)); vx=malloc(Pmax*4); vy=malloc(Pmax*4); ax=malloc(Pmax*4); ay=malloc(Pmax*4); rmin=malloc(Pmax*4); rex=malloc(Pmax*4); pblk=calloc(Pmax,1); alive=calloc(Pmax,1); tmp=malloc(Pmax*sizeof(int));
  lnT=malloc(65536*8); for (int t=0;t<65536;t++) lnT[t]=log(t+1.0);
  for (int k=0;k<NN;k++) T[k]=T0;
  for (int q=0;q<cloudN;q++){ double r=0.45*R*sqrt(rf()), th=2*M_PI*rf(); int k=(int)lround(cx0+r*cos(th))+N*(int)lround(cx0+r*sin(th)); newp(k,0,0); }
  double *Tsum=calloc(NN,8), *zsum=calloc(NN,8), *nsum=calloc(NN,8); long long *want=calloc(NN,8), *proc=calloc(NN,8);
  int every=sweeps/20; double Rf=0.75*R;
  printf("# N %d T0 %d D %g c %d ch %d kappa %g feed %g sweeps %d mode %d cloud %d\n",N,T0,D,c,ch,kappa,feed,sweeps,mode,cloudN);
  printf("# sweep packets releases_refused maxdepth_now maxdepth_ever depth_centre inflow/sw burn/sw active_frac blockedfrac_zeroT blockedfrac_src r_zero r_frozen r_half n_frozen rebound5 maxrebound exits exits_after_block Tmin_mean total_debt packets_in_debt_cells\n");
  long long l_in=0,l_burn=0,l_hops=0,l_bz=0,l_bs=0,l_w=0,l_p=0;
  for (int s=1;s<=sweeps;s++){
    double nf = s<=feed_stop? feed:0; int k=(int)nf; if (rf()<nf-k) k++;
    for (int q=0;q<k && P<Pmax;q++){ double th=2*M_PI*rf();
      if (Rd>0){ double r=Rd*sqrt(rf()); int kk=(int)lround(cx0+r*cos(th))+N*(int)lround(cx0+r*sin(th));
        // a release is itself a hand-over, so it obeys the waiting rule (otherwise feeding would bypass it)
        if (mode>=2 ? T[kk] < c*(nc[kk]+1) : T[kk] <= 0){ rejected++; continue; }
        newp(kk,0,0); continue; } double x=cx0+Rf*cos(th), y=cx0+Rf*sin(th);
      double ra=2*sqrt(rf()), ta=2*M_PI*rf(); double tx=cx0+ra*cos(ta)-x, ty=cx0+ra*sin(ta)-y, tl=sqrt(tx*tx+ty*ty);
      newp((int)lround(x)+N*(int)lround(y),v0*tx/tl,v0*ty/tl); }
    for (int q=0;q<NN;q++){ int i=(int)(rnd()%(uint64_t)NN);
      if (nc[i] && !isb(i)){ long long w0=wanted,p0=processed; update(i); want[i]+=wanted-w0; proc[i]+=processed-p0; } else update(i); }
    for (int i=0;i<NN;i++){ Tsum[i]+=T[i]; zsum[i]+=(T[i]<=0); nsum[i]+=nc[i]; }
    if (s%every==0){
      int mx=0, az=0, afz=0, ah=0, nfz=0; double tmin=1e30;
      for (int i=0;i<NN;i++){ if (nc[i]>mx) mx=nc[i]; double tm=Tsum[i]/every; if (tm<tmin) tmin=tm; if (tm<0.5) az++; if (tm<0.5*T0) ah++;
        if (nc[i]>0 && want[i]>0 && (double)proc[i]/want[i]<0.1){ afz++; nfz+=nc[i]; } }
      int reb=0, np=0; double mreb=0; for (int p=0;p<P;p++) if (alive[p]){ np++; if (pblk[p]){ double r=rad(pcell[p])-rmin[p]; if (r>=5) reb++; if (rex[p]>mreb) mreb=rex[p]; } }
      int ic=(N/2)*N+N/2; double dw=wanted-l_w; long long att=(hops-l_hops)+(blk_zero-l_bz)+(blk_src-l_bs);
      long long debt=0; int ninneg=0; for (int i=0;i<NN;i++) if (T[i]<0){ debt-=T[i]; ninneg+=nc[i]; }
      printf("%d %d %lld %d %d %d %.2f %.2f %.4f %.4f %.4f %.2f %.2f %.2f %d %d %.1f %lld %lld %.3f %lld %d\n",s,np,rejected,mx,maxdepth_ever,nc[ic],(inflow-l_in)/(double)every,(burn-l_burn)/(double)every,
        dw>0? (processed-l_p)/dw:1.0, att? (blk_zero-l_bz)/(double)att:0.0, att? (blk_src-l_bs)/(double)att:0.0, sqrt(az/M_PI), sqrt(afz/M_PI), sqrt(ah/M_PI), nfz, reb, mreb, exits, exits_blk, tmin, debt, ninneg);
      fflush(stdout);
      l_in=inflow; l_burn=burn; l_hops=hops; l_bz=blk_zero; l_bs=blk_src; l_w=wanted; l_p=processed;
      if (s==sweeps){   // radial profiles over the last window, and maps
        char fn[256]; sprintf(fn,"%s_prof.txt",pre); FILE*f=fopen(fn,"w"); int nb=(int)R+1; double *a=calloc(nb*6,8);
        for (int i=0;i<NN;i++){ int b=(int)lround(rad(i)); if (b>=nb) continue; a[b*6]++; a[b*6+1]+=Tsum[i]/every; a[b*6+2]+=nsum[i]/every; a[b*6+3]+=zsum[i]/every; a[b*6+4]+=want[i]; a[b*6+5]+=proc[i]; }
        fprintf(f,"# r cells meanT meanDepth zeroTfrac activity\n");
        for (int b=0;b<nb;b++) fprintf(f,"%d %g %g %g %g %g\n",b,a[b*6],a[b*6+1]/a[b*6],a[b*6+2]/a[b*6],a[b*6+3]/a[b*6],a[b*6+4]>0? a[b*6+5]/a[b*6+4]:-1);
        fclose(f); sprintf(fn,"%s_map.bin",pre); f=fopen(fn,"wb"); for (int i=0;i<NN;i++){ double r[2]={Tsum[i]/every,(double)nc[i]}; fwrite(r,8,2,f);} fclose(f);
      }
      memset(Tsum,0,NN*8); memset(zsum,0,NN*8); memset(nsum,0,NN*8); memset(want,0,NN*8); memset(proc,0,NN*8);
    }
  }
  return 0;
}
