// Simulated annealing for the margin-0 Ising perceptron ground state (paper3.tex, rem:percrs):
// min over sigma in {+-1}^p of sum_i ((X sigma)_i)_+^2 / n, X n x p with N(0,1/p) entries, n = alpha p.
// Output: p alpha sweeps seed sqrt(E_min/n)   (= min_sigma |(X sigma)_+|/sqrt n, i.e. V_1/n of the model).
// Usage: ./perc_sa p alpha sweeps seed      Compile: gcc -O3 -march=native -o perc_sa perc_sa.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s[2];
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
uint64_t nxt(void){uint64_t s0=s[0],s1=s[1],r=s0+s1;s1^=s0;s[0]=rotl(s0,55)^s1^(s1<<14);s[1]=rotl(s1,36);return r;}
double unif(){return (nxt()>>11)*(1.0/9007199254740992.0);}
double gauss(){double u=unif(),v=unif();if(u<1e-300)u=1e-300;return sqrt(-2*log(u))*cos(2*M_PI*v);}
static double dEflip(const double*y,const double*c,int sg,int n){ // change of sum y_+^2 when y -> y - 2 sg c
  double d=0; for(int i=0;i<n;i++){double a=y[i],b=a-2*sg*c[i]; double pa=a>0?a*a:0, pb=b>0?b*b:0; d+=pb-pa;} return d;}
int main(int argc,char**argv){
  int p=atoi(argv[1]); double alpha=atof(argv[2]); long sweeps=atol(argv[3]); int seed=atoi(argv[4]);
  int n=(int)lround(alpha*p);
  s[0]=0x9E3779B97F4A7C15ULL*(seed+1); s[1]=0xBF58476D1CE4E5B9ULL^(seed*7919+13); for(int i=0;i<20;i++)nxt();
  double*X=malloc(sizeof(double)*(size_t)n*p); for(long i=0;i<(long)n*p;i++)X[i]=gauss()/sqrt(p); // column j at X+j*n
  int*sg=malloc(sizeof(int)*(size_t)(p>0?p:1)); double*y=calloc(n,sizeof(double));
  for(int j=0;j<p;j++){sg[j]=(unif()<.5)?1:-1; for(int i=0;i<n;i++)y[i]+=sg[j]*X[(long)j*n+i];}
  double E=0; for(int i=0;i<n;i++)if(y[i]>0)E+=y[i]*y[i];
  double T0=1.0, T1=0.001, best=E;
  for(long sw=0;sw<sweeps;sw++){
    double T=T0*pow(T1/T0,(double)sw/(sweeps>1?sweeps-1:1));
    for(int it=0;it<p;it++){int j=nxt()%p; const double*c=X+(long)j*n;
      double dE=dEflip(y,c,sg[j],n);
      if(dE<=0||unif()<exp(-dE/T)){for(int i=0;i<n;i++)y[i]-=2*sg[j]*c[i]; sg[j]=-sg[j]; E+=dE;}
    }
    if(E<best)best=E;
  }
  int imp=1; while(imp){imp=0; for(int j=0;j<p;j++){const double*c=X+(long)j*n; double dE=dEflip(y,c,sg[j],n);
    if(dE<-1e-12){for(int i=0;i<n;i++)y[i]-=2*sg[j]*c[i]; sg[j]=-sg[j]; E+=dE; imp=1;}}}
  E=0; for(int i=0;i<n;i++)if(y[i]>0)E+=y[i]*y[i]; if(E<best)best=E;
  printf("%d %g %ld %d %.6f\n",p,alpha,sweeps,seed,sqrt(best/n));
  return 0;}
