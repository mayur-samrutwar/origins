// Symmetric velocity Verlet. In the rigid controls store linear velocity at
// index i and the laboratory-frame angular momentum at i+1.
static inline Vec rotate3(Vec x,Vec n,Real a) {
    Real s=sin(a*Real(.5));
    Vec b=cross(n,x);
    return x+sin(a)*b+2*s*s*cross(n,b);
}
static inline Vec com(LOCAL const Vec *x,int i) {
    return x[i]+(atom_mass(1)/Real(15.02347509669))*
        ((x[i+1]-x[i])+(x[i+2]-x[i])+(x[i+3]-x[i]));
}
static inline void rigid_drift(LOCAL Vec *x,LOCAL const Vec *v,int i,Real dt,Real radius) {
    Vec ex=unit3(x[i+1]-x[i]),n=unit3(cross(ex,x[i+2]-x[i]));
    Vec J=v[i+1];
    Real mag=length3(J);
    Vec axis=mag>0?J/mag:n;
    Real inertia=Real(1.5)*atom_mass(1)*radius*radius;
    Real a=mag*dt/inertia,b=-Real(.5)*dot(J,n)*dt/inertia;
    ex=rotate3(rotate3(ex,n,b),axis,a);
    n=unit3(rotate3(n,axis,a));
    ex=unit3(ex-dot(ex,n)*n);
    Vec ey=cross(n,ex);
    x[i]+=dt*v[i];
    x[i+1]=x[i]+radius*ex;
    x[i+2]=x[i]+radius*(Real(.8660254037844386)*ey-Real(.5)*ex);
    x[i+3]=x[i]-radius*(Real(.8660254037844386)*ey+Real(.5)*ex);
}

static inline void kick3(LOCAL const Vec *x, LOCAL Vec *v,LOCAL const Vec *g, bool flex, Real scale) {
    if(flex){
        for(int i=0;i<8;i++)v[i]-=g[i]*(scale/atom_mass(i));
    } else {
        for(int i=0;i<8;i+=4) {
            Vec total=g[i], torque={0,0,0};
            for(int k=i+1;k<=i+3;k++){
                total+=g[k];
                torque+=cross(x[k]-x[i],g[k]);
            }
            v[i]-=(scale/Real(15.02347509669))*total;
            v[i+1]-=scale*torque;
        }
    }
}

static inline Real motion(LOCAL const Vec *x,LOCAL const Vec *v,bool flex,PARAM const Real *p) {
    Real value=0;
    if(flex){
        for (int k=0;k<8;k++) value+=atom_mass(k)*dot(v[k],v[k]);
    } else {
        Real I=Real(1.5)*atom_mass(1)*p[11]*p[11];
        for(int i=0;i<8;i+=4){
            Vec n=unit3(cross(x[i+1]-x[i],x[i+2]-x[i]));
            Real j=dot(v[i+1],n);
            value+=Real(15.02347509669)*dot(v[i],v[i])+
                   (dot(v[i+1],v[i+1])-Real(.5)*j*j)/I;
        }
    }
    return value*Real(.5)*p[8];
}

#ifdef PIVOT_TRACK
// Post-score diagnostic only. This Boolean is never used in the equations
// of motion, timestep, first-passage criterion or termination checks.
static inline bool enclosed(LOCAL const Vec *x,Real d,Real s){
    Vec r=x[4]-x[0];
    if(dot(r,r)>(s+2*d)*(s+2*d))return false;
    Vec a=d*unit3(cross(x[2]-x[1],x[3]-x[1]));
    Vec b=d*unit3(cross(x[6]-x[5],x[7]-x[5]));
    for(int i=-1;i<=1;i+=2)for(int j=-1;j<=1;j+=2){
        Vec t=r+Real(i)*a-Real(j)*b;
        if(dot(t,t)<=s*s)return true;
    }
    return false;
}
#endif
static inline void simulate(DATA const Real *in,DATA Real *out,PARAM const Real *p,
                           bool flex,DATA Real *track,int stride) {
    Vec x[8],v[8],g[8];
    for(int k=0;k<8;k++) {
        x[k]=Vec{in[3*k],in[3*k+1],in[3*k+2]};
        v[k]=Vec{in[24+3*k],in[25+3*k],in[26+3*k]};
    }
    Real dt=p[9],scale=Real(.5)*dt/p[8],mh=0,ms=0;
    Real E0=potential(x,g,p,flex,mh,ms)+motion(x,v,flex,p);
    Real rmin=length3(x[4]-x[0]),err=0,peak=0;
    int n=0,status=0;
#ifdef PIVOT_TRACK
    int entries=0,exits=0;
    bool inside=enclosed(x,p[649],p[650]);
#endif
    int limit=int(p[10]/dt);
    for(int s=0;s<limit;s++){
#ifndef __METAL_VERSION__
        if(stride && s%stride==0) {
            for(int k=0;k<8;k++){
                for(int j=0;j<3;j++) track[(s/stride)*24+k*3+j]=x[k][j];
            }
        }
#endif
        kick3(x,v,g,flex,scale);
        if(flex) {
            for(int k=0;k<8;k++) x[k]+=v[k]*dt;
        } else {
            rigid_drift(x,v,0,dt,p[11]);
            rigid_drift(x,v,4,dt,p[11]);
        }
        Real val=potential(x,g,p,flex,mh,ms);
        kick3(x,v,g,flex,scale);
        Real r=length3(x[4]-x[0]);
#ifdef PIVOT_TRACK
        bool next_inside=enclosed(x,p[649],p[650]);
        if(inside!=next_inside){
            if(next_inside)entries++;
            else exits++;
        }
        inside=next_inside;
#endif
        if(r<rmin) rmin=r;
        n=s+1;
        if(ms>Real(.40) || mh>Real(.60))status=-1;
        else if(r<=Real(2.60)) status=2;
#ifdef PIVOT
        else if(r>Real(9.60) && length3(com(x,4)-com(x,0))>=Real(10.05)) status=1;
#else
        else if(r>Real(7.60) && length3(com(x,4)-com(x,0))>=Real(8.05)) status=1;
#endif
        if(status || (s%8==0) || n==limit){
            err=abs1(val+motion(x,v,flex,p)-E0);
            if(err>peak)peak=err;
        }
        if(status) break;
    }
    out[0]=rmin; out[1]=n; out[2]=status; out[3]=peak;
    out[4]=err;out[5]=E0;
#ifdef PIVOT_TRACK
    out[6]=Real(entries);out[7]=Real(exits);
#else
    out[6]=mh;out[7]=ms;
#endif
}

#ifdef __METAL_VERSION__
kernel void methyl(device const float *in [[buffer(0)]],device float *out [[buffer(1)]],
                   constant float *p [[buffer(2)]],constant uint &mode [[buffer(3)]],
                   uint i [[thread_position_in_grid]]){
#ifdef PIVOT
    // Equilibrium surface samples need only the pair energy.
    if(mode==2){
        Vec x[8],g[8];
        for(int k=0;k<8;k++){
            uint j=24*i+3*k;
            x[k]=Vec{in[j],in[j+1],in[j+2]};
        }
        Real h=0,s=0;
        out[i]=potential(x,g,p,false,h,s);
        return;
    }
#endif
    simulate(in+48*i,out+8*i,p,mode!=0,out+8*i,0);
}
#endif
