#include "helium_kernel.h"
extern "C" void he_cpu(const double *x, double *out, const double *c, unsigned count) {
    for(unsigned i=0;i<count;++i) trajectory(x+9*i,out+6*i,c,12000);
}
extern "C" void he_long(const double *x, double *out, const double *c, unsigned count) {
    for(unsigned i=0;i<count;++i) trajectory(x+9*i,out+6*i,c,120000);
}
extern "C" void he_field(const double *r,double *out,const double *c) {
    const Vec p={r[0],r[1],r[2]};
    Vec f=field(p,c,out[0]);
    out[1]=f.x;
    out[2]=f.y;
    out[3]=f.z;
}
