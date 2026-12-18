#include "flex_kernel.h"
#include "flex_step.h"
extern "C" void methyl_cpu(const double *input,double *out,const double *p,unsigned n,unsigned mode){
    for(unsigned i=0;i<n;i++)simulate(input+48*i,out+8*i,p,mode!=0,nullptr,0);
}
extern "C" void methyl_trace(const double *input,double *out,const double *p,unsigned mode,double *track,int stride){
    simulate(input,out,p,mode!=0,track,stride);
}
extern "C" void methyl_field(const double *xyz,double *out,const double *p,unsigned mode){
    Vec x[8],g[8];
    for(int k=0;k<8;k++) x[k]=Vec{xyz[k*3],xyz[k*3+1],xyz[k*3+2]};
    double h=0,s=0;
    out[0]=potential(x,g,p,mode!=0,h,s);
    for(int i=0;i<8;i++)for(int j=0;j<3;j++)out[1+3*i+j]=g[i][j];
}
