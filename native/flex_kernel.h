// Methyl entrance dynamics. Same analytic energy gradient for CPU and Metal.
// Positions in A, time in fs, energy in eV, mass in u.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef float Real;
typedef float3 Vec;
#define PARAM constant
#define DATA device
#define LOCAL thread
#else
#include <cmath>
using std::sqrt; using std::sin; using std::exp;
typedef double Real;
typedef double Vec __attribute__((ext_vector_type(3)));
#define PARAM
#define DATA
#define LOCAL
static inline Real dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline Vec cross(Vec a,Vec b){
    return Vec{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
#endif
static inline Real length3(Vec v) { return sqrt(dot(v,v)); }
static inline Vec unit3(Vec v) { return v/length3(v); }
static inline Real atom_mass(int i) { return (i%4==0)?Real(12):Real(1.00782503223); }
static inline Real abs1(Real x) { return x>0?x:-x; }
struct Group {
    Vec n;
    Real area,h,stretch;
    Real l[3],ch[3];
};

static inline Group describe_group(LOCAL const Vec *x, int i, int j, Real R) {
    Group t;
    Vec w=cross(x[i+2]-x[i+1],x[i+3]-x[i+1]);
    t.area=length3(w);
    t.n=w/t.area;
    t.h=dot(t.n,x[i]-(x[i+1]+x[i+2]+x[i+3])/Real(3));
    t.stretch=0;
    for(int k=0;k<3;k++){
        t.l[k]=length3(x[i+k+1]-x[i]);
        t.stretch+=t.l[k];
        t.ch[k]=exp(2*(R-length3(x[i+k+1]-x[j])-1));
    }
    return t;
}

#ifdef PIVOT
#include "pivot.h"
#endif
static inline Real internal(LOCAL const Vec *x, LOCAL Vec *grad, int i, LOCAL const Group &t,
                            Vec dnormal,Real dh,Real dl,PARAM const Real *p,bool flex) {
    Real energy=0;
    Real ds[3]={dl,dl,dl};
    if(flex){
        Real edges[3],mean=0;
        for(int k=0;k<3;k++){
            edges[k]=length3(x[i+1+(k+1)%3]-x[i+1+(k+2)%3]);
            mean+=edges[k]/Real(3);
        }
        Real sum=t.stretch-3*p[0],h2=t.h*t.h;
        energy=Real(.5)*(p[2]*sum*sum+p[5]*h2)+p[6]*h2*h2+p[7]*sum*h2;
        dh+=t.h*(p[5]+4*p[6]*h2+2*p[7]*sum);
#ifdef PIVOT
        Real db[3];
        energy+=anharmonic(t,edges,mean,p,ds,db,dh);
#endif
        for(int k=0;k<3;k++){
            Real s=t.l[k]-p[0],b=edges[k]-mean;
            energy+=Real(.5)*(p[1]*s*s+p[3]*b*b)+p[4]*s*b;
            ds[k]+=p[1]*s+p[2]*sum+p[4]*b+p[7]*h2;
            int u=i+1+(k+1)%3,v=i+1+(k+2)%3;
            Real dedge=p[3]*b+p[4]*(s-sum/Real(3));
#ifdef PIVOT
            dedge+=db[k];
#endif
            Vec de=(x[u]-x[v])*(dedge/edges[k]);
            grad[u]+=de;
            grad[v]-=de;
        }
    }
    for(int k=0;k<3;k++){
        Vec g=(x[i+k+1]-x[i])*(ds[k]/t.l[k]);
        grad[i+k+1]+=g-t.n*(dh/Real(3));
        grad[i]-=g;
    }
    grad[i]+=dh*t.n;
    Vec q=dnormal+dh*(x[i]-(x[i+1]+x[i+2]+x[i+3])/Real(3));
    q=(q-t.n*dot(q,t.n))/t.area;
    Vec v=cross(x[i+3]-x[i+1],q),w=cross(q,x[i+2]-x[i+1]);
    grad[i+2]+=v;
    grad[i+3]+=w;
    grad[i+1]-=v+w;
    return energy;
}

static inline Real potential(LOCAL const Vec *x, LOCAL Vec *grad, PARAM const Real *p,
                             bool flex,LOCAL Real &maxh,LOCAL Real &maxs) {
    Vec y=x[4]-x[0];
    Real R=length3(y);
    Vec axis=y/R;
    Group A=describe_group(x,0,4,R),B=describe_group(x,4,0,R);
    for(int k=0;k<8;k++)grad[k]=Vec{0,0,0};
    Real a=dot(A.n,axis),b=dot(B.n,axis),c=dot(A.n,B.n);
    Real h=A.h,g=B.h;
    if(abs1(h)>maxh) maxh=abs1(h);
    if(abs1(g)>maxh) maxh=abs1(g);
    Real va=0,vb=0,x2=0,y1=0,y2=0,hh[9];
    for(int k=0;k<3;k++){
        va+=A.ch[k];vb+=B.ch[k];
        x2+=A.ch[k]*A.ch[k]+B.ch[k]*B.ch[k];
        if(abs1(A.l[k]-p[0])>maxs)maxs=abs1(A.l[k]-p[0]);
        if(abs1(B.l[k]-p[0])>maxs)maxs=abs1(B.l[k]-p[0]);
        for(int l=0;l<3;l++){
            Real t=exp(2*(R-length3(x[1+k]-x[5+l])-Real(1.5)));
            hh[3*k+l]=t;
            y1+=t;y2+=t*t;
        }
    }
    Real f[15]={1,a*a+b*b,a*a*b*b,c*c,a*b*c,va+vb,x2,y1,y2,(va-vb)*(a*a-b*b),
                h*a-g*b,c*(h*b-g*a),A.stretch+B.stretch-Real(6.537360252655194),
                h*h+g*g,h*a*b*b-g*b*a*a};
    Real w[15];
    for(int i=0;i<15;i++)w[i]=0;
    Real z=exp(Real(-.9)*(R-Real(2.6))),E=0,dR=0;
    int id=12;
#ifdef PIVOT
    // The truncated Stage 4 interpolation has exactly zero weight outside
    // these limits. Avoid all 120 polynomial evaluations during free flight.
    if(R<(p[612]!=0?Real(5.8):Real(8)))
#endif
    for(int i=0;i<15;i++){
        for(int j=i;j<15;j++,id+=5){
            Real u=p[id+4],du=0;
            for(int k=3;k>=0;k--){
                du=du*z+u;
                u=u*z+p[id+k];
            }
            Real t=u*z;
            E+=f[i]*f[j]*t;
            dR-=Real(.9)*z*(du*z+u)*f[i]*f[j];
            w[i]+=t*f[j];
            w[j]+=t*f[i];
        }
    }
#ifdef PIVOT
    if(p[612]!=0)outer_field(R,f,w,p,E,dR);
    else
#endif
    if(R>6){
        Real t=(R>=8)?Real(1):(R-6)*Real(.5);
        Real scale=1-t*t*t*(10+t*(-15+6*t));
        dR=scale*dR-15*t*t*(1-t)*(1-t)*E;
        E*=scale;
        for(int i=0;i<15;i++)w[i]*=scale;
    }
    Real da=2*a*(w[1]+b*b*w[2]+(va-vb)*w[9])+b*c*w[4]+h*w[10]-c*g*w[11]+(h*b*b-2*a*g*b)*w[14];
    Real db=2*b*(w[1]+a*a*w[2]-(va-vb)*w[9])+a*c*w[4]-g*w[10]+c*h*w[11]+(2*b*h*a-g*a*a)*w[14];
    Real dc=2*c*w[3]+a*b*w[4]+(h*b-g*a)*w[11];
    Real dh=a*w[10]+c*b*w[11]+2*h*w[13]+a*b*b*w[14];
    Real dg=-b*w[10]-c*a*w[11]+2*g*w[13]-b*a*a*w[14];
    for(int k=0;k<3;k++){
        Real v=2*A.ch[k]*(w[5]+2*A.ch[k]*w[6]+(a*a-b*b)*w[9]);
        Real t=2*B.ch[k]*(w[5]+2*B.ch[k]*w[6]-(a*a-b*b)*w[9]);
        dR+=v+t;
        Vec ca=v*unit3(x[k+1]-x[4]),cb=t*unit3(x[k+5]-x[0]);
        grad[k+1]-=ca;grad[4]+=ca;
        grad[k+5]-=cb;grad[0]+=cb;
        for(int l=0;l<3;l++){
            Real s=hh[k*3+l];
            Real e=2*s*(w[7]+2*s*w[8]);
            Vec d=e*unit3(x[k+1]-x[l+5]);
            grad[k+1]-=d;grad[l+5]+=d;
            dR+=e;
        }
    }
    Vec radial=dR*axis+(da*(A.n-a*axis)+db*(B.n-b*axis))/R;
    grad[4]+=radial;grad[0]-=radial;
    E+=internal(x,grad,0,A,da*axis+dc*B.n,dh,w[12],p,flex);
    E+=internal(x,grad,4,B,db*axis+dc*A.n,dg,w[12],p,flex);
    return E;
}
