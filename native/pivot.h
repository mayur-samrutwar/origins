// Extra coefficients after the unchanged 612-element Stage 4 parameter vector.
// 612 enables the outer model, 613..619 basis, 620..629 multipoles,
// 630..648 the damped local polynomial (all zero for the two controls).
static inline Real ramp(Real r,Real left,Real right,LOCAL Real &deriv) {
    Real t=r<=left?Real(0):(r>=right?Real(1):(r-left)/(right-left));
    deriv=30*t*t*(1-t)*(1-t)/(right-left);
    return t*t*t*(10+t*(-15+6*t));
}

static inline void outer_field(Real r,LOCAL const Real *f,LOCAL Real *w,PARAM const Real *p,
                               LOCAL Real &E,LOCAL Real &dR) {
    Real ds,dv,dcut;
    Real s=ramp(r,Real(2.6),Real(3.1),ds);
    Real v=ramp(r,Real(4.6),Real(5.8),dv);
    Real cut=1-ramp(r,Real(8),Real(10),dcut);
    Real inv=1/r,u=Real(3.6)*inv;
    u=u*u*u; u*=u;
    Real r5=inv*inv*inv*inv*inv,r6=r5*inv;
    Real D=0,Q=0,C=0;
    for(int k=0;k<5;k++){
        D+=p[613+k]*f[k];
        Q+=p[620+k]*f[k];
        C+=p[625+k]*f[k];
    }
    D=(D+p[618]*f[7])*u;
    Q*=r5; C*=r6;
    Real short_term=p[619]*exp(-3*(r-Real(3.6)));
    E+=s*(D+short_term);
    dR+=ds*(D+short_term)-s*(6*inv*D+3*short_term);
    dR=(1-v)*dR+v*inv*(6*C-5*Q)+dv*(Q-C-E);
    E=(1-v)*E+v*(Q-C);
    dR=cut*dR-dcut*E;
    E*=cut;
    w[7]+=s*p[618]*u;
    for(int k=0;k<5;k++){
        w[k]+=s*p[613+k]*u;
        w[k]=cut*((1-v)*w[k]+v*(p[620+k]*r5-p[625+k]*r6));
    }
    for(int k=5;k<15;k++)w[k]*=cut*(1-v);
}

static inline Real anharmonic(LOCAL const Group &g,LOCAL const Real *edges,
                              Real mean,PARAM const Real *p,LOCAL Real *ds,
                              LOCAL Real *db,LOCAL Real &dh) {
    PARAM const Real *a=p+630;
    Real h=g.h,H=h*h,S=g.stretch-3*p[0];
    Real A=0,B=0,C=0,raw=0;
    for(int k=0;k<3;k++){
        Real s=g.l[k]-p[0],b=edges[k]-mean;
        A+=s*s; B+=b*b; C+=s*b;
        raw+=s*s*(s*(a[0]+a[1]*s)+b*(a[4]+a[6]*b))+b*b*(b*(a[2]+a[3]*b)+a[5]*s);
    }
    Real X=a[7]*A+a[8]*B+a[9]*C;
    Real Y=a[14]*A+a[15]*B+a[16]*C;
    raw+=H*(X+H*(a[10]+H*a[11])+S*(a[12]+H*a[13]+S*a[18]))+S*(Y+S*S*a[17]);
    Real u=Real(1)/(Real(.32)*Real(.32)),v=Real(1)/(Real(.80)*Real(.80));
    Real l=Real(1)/(Real(.78)*Real(.78));
    Real t=A*u+B*v+H*l,scale=1/(1+t*t*t*t);
    Real dt=-4*t*t*t*raw*scale;
    Real dS=H*(a[12]+H*a[13]+2*S*a[18])+Y+3*S*S*a[17];
    Real dA=H*a[7]+S*a[14]+dt*u,dB=H*a[8]+S*a[15]+dt*v,dC=H*a[9]+S*a[16];
    dh+=2*h*scale*(X+H*(2*a[10]+3*H*a[11])+S*(a[12]+2*H*a[13]+S*a[18])+dt*l);
    Real avg=0;
    for(int k=0;k<3;k++){
        Real s=g.l[k]-p[0],b=edges[k]-mean;
        ds[k]+=scale*(s*s*(3*a[0]+4*a[1]*s)+2*s*b*(a[4]+a[6]*b)+a[5]*b*b+
                     dS+2*s*dA+b*dC);
        db[k]=scale*(b*b*(3*a[2]+4*a[3]*b)+s*s*(a[4]+2*a[6]*b)+2*a[5]*s*b+
                     2*b*dB+s*dC);
        avg+=db[k]/Real(3);
    }
    for(int k=0;k<3;k++)db[k]-=avg;
    return raw*scale;
}
