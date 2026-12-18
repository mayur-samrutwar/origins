#include "flex_kernel.h"

// Evaluate only the intermolecular energy in a set of independent surface
// samples. Clang can eliminate unused gradient operations from this call.
extern "C" void pivot_energy(const double *xyz,double *out,const double *p,unsigned n) {
    for(unsigned i=0;i<n;i++){
        Vec x[8],g[8];
        for(int k=0;k<8;k++) x[k]=Vec{xyz[k*3],xyz[k*3+1],xyz[k*3+2]};
        double h=0,s=0;
        out[i]=potential(x,g,p,false,h,s);
        xyz+=24;
    }
}
extern "C" void pivot_vibrations(const double *xyz,double *out,const double *p,unsigned n) {
    for(unsigned i=0;i<n;i++){
        Vec x[4],gradient[4];
        for(int k=0;k<4;k++){
            x[k]=Vec{xyz[k*3],xyz[k*3+1],xyz[k*3+2]};
            gradient[k]=Vec{0,0,0};
        }
        Group group=describe_group(x,0,0,0);
        out[i]=internal(x,gradient,0,group,Vec{0,0,0},0,0,p,true);
        xyz+=12;
    }
}
