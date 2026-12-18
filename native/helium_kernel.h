// Relative motion of a He atom and a rigid symmetric top in the body frame.
// Build the same equations for a double CPU reference and single-precision Metal.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef float Real;
typedef float3 Vec;
#define PARAM constant
#define DATA device
#define OUT thread
#else
#include <cmath>
using std::cosh;
using std::sin;
using std::sinh;
using std::sqrt;
typedef double Real;
typedef double Vec __attribute__((ext_vector_type(3)));
#define PARAM
#define DATA
#define OUT
static inline Real dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
static inline Vec cross(Vec a, Vec b) {
    return Vec{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
#endif

static inline Real norm3(Vec a) { return sqrt(dot(a,a)); }
static inline Vec turn(Vec v, Vec axis, Real sine, Real versine) {
    Vec c=cross(axis,v);
    return v+sine*c+versine*cross(axis,c);
}
static inline Real versin(Real a) {
    Real s=sin(a*Real(0.5));
    return 2*s*s;
}

// Polynomial in z and d=x^3-3xy^2 on the unit sphere. Each coefficient
// has a cubic radial spline. Differentiate both position dependencies.
static inline Vec field(Vec pos, PARAM const Real *c, OUT Real &energy) {
    const Real r=norm3(pos);
    const PARAM Real *knots=c+6;
    const Vec zero={0,0,0};
    energy=0;
    if (r>=knots[16] || r<knots[0]) return zero;
    const Vec n=pos/r;
    int j=0;
    while (j<15 && r>=knots[j+1]) ++j;
    Real dx=r-knots[j];
    const PARAM Real *co=c+23+j*76;
    Real z[13],d[5];
    z[0]=d[0]=1;
    for (int k=1;k<=12;++k) z[k]=z[k-1]*n.z;
    const Real f=n.x*(n.x*n.x-3*n.y*n.y);
    for (int k=1;k<=4;++k) d[k]=d[k-1]*f;
    Real u=0,dr=0,dz=0,dd=0;
    int idx=0;
    for(int q=0;q<=4;++q) {
        for(int p=q%2;p+3*q<=12;p+=2,++idx) {
            const Real a=co[idx],b=co[idx+19],e=co[idx+38],h=co[idx+57];
            const Real w=((a*dx+b)*dx+e)*dx+h;
            const Real basis=z[p]*d[q];
            u+=w*basis;
            dr+=((3*a*dx+2*b)*dx+e)*basis;
            if(p) dz+=p*w*z[p-1]*d[q];
            if(q) dd+=q*w*z[p]*d[q-1];
        }
    }
    const Vec grad={3*(n.x*n.x-n.y*n.y)*dd,-6*n.x*n.y*dd,dz};
    energy=c[4]*sinh(u);
    Vec force=-c[4]*cosh(u)*(n*dr+(grad-n*dot(n,grad))/r);
    if (j==15) {
        const Real span=knots[16]-knots[15];
        const Real t=dx/span;
        const Real w=1-t*t*t*(10+t*(-15+6*t));
        force=w*force+n*(30*t*t*(1-t)*(1-t)/span)*energy;
        energy*=w;
    }
    return force;
}
static inline Real rotational(Vec L, PARAM const Real *c) {
    return Real(0.5)*c[3]*((L.x*L.x+L.y*L.y)/c[1]+L.z*L.z/c[2]);
}

// State R [A], relative velocity [A/fs], body angular momentum [u A^2/fs].
// Output contains no bond labels. The only exit surface is the launch sphere.
static inline void trajectory(DATA const Real *input, DATA Real *out, PARAM const Real *c,
                              Real horizon) {
    Vec r={input[0],input[1],input[2]};
    Vec v={input[3],input[4],input[5]};
    Vec L={input[6],input[7],input[8]};
    const Real mu=c[0],dt=c[5],kick=dt*Real(0.5)/c[3];
    const Real e0=rotational(L,c),t0=Real(0.5)*mu*c[3]*dot(v,v);
    const Real J0=norm3(L+mu*cross(r,v));
    const Vec axisZ={0,0,1};
    Real U=0,closest=norm3(r);
    Vec F=field(r,c,U);
    const Real u0=U;
    int status=0,steps=0;
    const int limit=int(horizon/dt);
    for(int i=0;i<limit;++i) {
        v+=(kick/mu)*F;
        L-=kick*cross(r,F);
        r+=dt*v;
        // Exact torque-free propagator: space-fixed precession around J
        // followed by spin around the symmetry axis, inverted for body axes.
        Real mag=norm3(L);
        Vec axis=mag>0?L/mag:axisZ;
        Real a=-dt*mag/c[1],b=-dt*L.z*(1/c[2]-1/c[1]);
        Real sa=sin(a),da=versin(a),sb=sin(b),db=versin(b);
        r=turn(turn(r,axis,sa,da),axisZ,sb,db);
        v=turn(turn(v,axis,sa,da),axisZ,sb,db);
        L=turn(L,axisZ,sb,db);
        const Real R=norm3(r);
        if(R<closest) closest=R;
        steps=i+1;
        if (R<c[6]) { status=-1;break; }
        F=field(r,c,U);
        L-=kick*cross(r,F);
        v+=(kick/mu)*F;
        if(R>=c[22] && dot(r,v)>0) {status=1;break;}
    }
    Real delta=rotational(L,c)-e0;
    out[0]=delta;
    out[1]=delta+(Real(0.5)*mu*c[3]*dot(v,v)-t0)+(U-u0);
    out[2]=norm3(L+mu*cross(r,v))-J0;
    out[3]=closest;
    out[4]=steps;
    out[5]=status;
}
#ifdef __METAL_VERSION__
kernel void collide(device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
                    constant float *c [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    trajectory(x+9*i,out+6*i,c,12000);
}
#endif
