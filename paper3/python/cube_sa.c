// SA for min_sigma |X sigma|^2/n, X n x p with N(0,1/p) entries. Output sqrt(e).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s[2];
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
uint64_t nxt(void){uint64_t s0=s[0],s1=s[1],r=s0+s1;s1^=s0;s[0]=rotl(s0,55)^s1^(s1<<14);s[1]=rotl(s1,36);return r;}
double unif(){return (nxt()>>11)*(1.0/9007199254740992.0);}
double gauss(){double u=unif(),v=unif();if(u<1e-300)u=1e-300;return sqrt(-2*log(u))*cos(2*M_PI*v);}
int main(int argc,char**argv){
  int p=atoi(argv[1]); double alpha=atof(argv[2]); long sweeps=atol(argv[3]); int seed=atoi(argv[4]); int restarts=argc>5?atoi(argv[5]):1;
  int n=(int)lround(alpha*p);
  s[0]=0x9E3779B97F4A7C15ULL*(seed+1); s[1]=0xBF58476D1CE4E5B9ULL^(seed*7919+13); for(int i=0;i<20;i++)nxt();
  double*X=malloc(sizeof(double)*n*p); for(long i=0;i<(long)n*p;i++)X[i]=gauss()/sqrt(p);
  double*W=calloc((size_t)p*p,sizeof(double));
  for(int i=0;i<p;i++)for(int j=i;j<p;j++){double a=0;for(int r=0;r<n;r++)a+=X[(long)r*p+i]*X[(long)r*p+j];W[(long)i*p+j]=a;W[(long)j*p+i]=a;}
  int*sg=malloc(sizeof(int)*p); double*h=malloc(sizeof(double)*p); double best=1e300;
  for(int rs=0;rs<restarts;rs++){
  for(int i=0;i<p;i++)sg[i]=(unif()<.5)?1:-1;
  double E=0; for(int i=0;i<p;i++){double a=0;for(int j=0;j<p;j++)a+=W[(long)i*p+j]*sg[j];h[i]=a;E+=a*sg[i];}
  double T0=2.0, T1=0.002;
  for(long sw=0;sw<sweeps;sw++){
    double T=T0*pow(T1/T0,(double)sw/(sweeps-1));
    for(int it=0;it<p;it++){int i=nxt()%p;
      double dE=4*(W[(long)i*p+i]-sg[i]*h[i]);
      if(dE<=0||unif()<exp(-dE/T)){int d=-2*sg[i];sg[i]=-sg[i];E+=dE;double*Wi=W+(long)i*p;for(int j=0;j<p;j++)h[j]+=d*Wi[j];}
    }
  }
  // greedy finish
  int imp=1;while(imp){imp=0;for(int i=0;i<p;i++){double dE=4*(W[(long)i*p+i]-sg[i]*h[i]);if(dE< -1e-12){int d=-2*sg[i];sg[i]=-sg[i];E+=dE;double*Wi=W+(long)i*p;for(int j=0;j<p;j++)h[j]+=d*Wi[j];imp=1;}}}
  if(E<best)best=E;
  }
  printf("%d %g %d %.9f %ld\n",p,alpha,seed,sqrt(best/n),sweeps);
  return 0;}
