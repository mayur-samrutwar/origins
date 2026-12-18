"""Specialize the NO2 polynomial at build time. No runtime code generation."""
def compile_polynomial(model):
    """Emit straight-line double-precision arithmetic in the reference order.

    Every term is a product minus zero or more earlier terms. Collect adjoint
    contributions in the same order as the scalar reverse pass. This eliminates
    indexed reads, zeroing scratch arrays, and loop dispatch on every time step.
    """
    terms,indices = model['terms'],model['indices']
    out = ['function compiledPolynomial(t,w,g){',
           'const f1=t[2]+t[1],f2=t[0],f3=t[2]*t[1];']
    for i,(a,b,*subs) in enumerate(terms,4):
        if any(k<1 or k>=i for k in (a,b,*subs)):
            raise ValueError(f'Bad dependency for polynomial {i}')
        out.append(f'const f{i}=f{a}*f{b}'+''.join(f'-f{k}' for k in subs)+';')
    out.append('let sum=0;')
    weights = {k:f'w[{i}]' for i,k in enumerate(indices)}
    out.extend(f'sum+=f{k}*{w};' for k,w in weights.items())
    contributions = {i:[weights.get(i,'0')] for i in range(1,4+len(terms))}
    for i in reversed(range(1,4+len(terms))):
        out.append(f'const d{i}='+''.join(contributions[i])+';')
        if i>=4:
            a,b,*subs = terms[i-4]
            contributions[a].append(f'+d{i}*f{b}')
            contributions[b].append(f'+d{i}*f{a}')
            for k in subs:
                contributions[k].append(f'-d{i}')
    out.append('g[1]=d1;g[2]=d2;g[3]=d3;return sum;\n}')
    return '\n'.join(out)+'\n'
