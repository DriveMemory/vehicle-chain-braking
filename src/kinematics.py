"""Exact equal-speed recurrences and an independent, continuous-time event solver.
Units SI. Levels physically reachable in a stop include both endpoints. See paper.
Rows in a trajectory contain [time, position increment, speed, brake, brake jerk].
"""
import math
import numpy as np
from numba import njit

@njit(cache=True)
def critical(x, B, h, r, mode):
    # 0: constant, 1: one switch, 2: endpoint screen only
    z=r-h
    if mode==0:
        return x+z+max(0.,z-r*.5)**2/h
    if mode==1:
        return z+max(x,B*max(0.,z/r-r/(4*B))**2)
    return x+z

@njit(cache=True)
def normalized_level(k,K,grid,lo,hi):
    u=k/K
    if grid==0: return u
    if grid==1: return hi*u/(lo+(hi-lo)*u)
    return u*u

@njit(cache=True)
def reserve(gaps,v,lags,lo,hi,mode,K=0,grid=0,tol=1e-12):
    """Return number of feasible follower links and their infima or actual levels.
    K=0 means unquantized. grid 0: stopping advance, 1: uniform rates, 2: uniform switches.
    """
    n=len(gaps)
    B=v*(1/lo-1/hi)/2.
    x=0.
    levels=np.full(n+1,np.nan)
    levels[0]=0.
    for i in range(n):
        if gaps[i]<=0.:return i,levels
        c=critical(x,B,gaps[i]/v,lags[i],mode)
        if c>=B-tol:return i,levels
        if K==0:x=max(0.,c)
        else:
            a=0;b=K
            while a<b:
                k=(a+b)//2
                if B*normalized_level(k,K,grid,lo,hi)>c+tol:b=k
                else:a=k+1
            x=B*normalized_level(a,K,grid,lo,hi)
        levels[i+1]=x
    return n,levels

@njit(cache=True)
def advance(P,n,dt,b,J):
    # Begin a polynomial segment at P[n], integrate at most until rest.
    if dt<=0.:return n
    x=P[n,1]; v=P[n,2]
    if v<=0.:return n
    P[n,3]=b;P[n,4]=J
    stop=math.inf
    if J>0.: stop=2*v/(b+math.sqrt(b*b+2*J*v))
    elif b>0.:stop=v/b
    s=min(dt,stop)
    P[n+1,0]=P[n,0]+s
    P[n+1,1]=x+s*(v-s*(.5*b+s*J/6.))
    P[n+1,2]=0. if dt>=stop else max(0.,v-s*(b+.5*s*J))
    P[n+1,3]=0.;P[n+1,4]=0.
    return n+1

@njit(cache=True)
def build(P,v,start,b1,b2,sw,J):
    # After the onset, command b1 until sw s later, then b2>=b1. J=0 is ideal.
    P[0,0]=0.;P[0,1]=0.;P[0,2]=v;P[0,3]=0.;P[0,4]=0.
    n=advance(P,0,start,0.,0.)
    if J==0.:
        if sw>0.:n=advance(P,n,sw,b1,0.)
        return advance(P,n,math.inf,b2,0.)
    ramp=min(sw,b1/J)
    n=advance(P,n,ramp,0.,J)
    n=advance(P,n,sw-ramp,b1,0.)
    b=min(b1,sw*J)
    n=advance(P,n,(b2-b)/J,b,J)
    return advance(P,n,math.inf,b2,0.)

@njit(cache=True)
def state(P,i,t):
    h=t-P[i,0]
    x=P[i,1];v=P[i,2];b=P[i,3];j=P[i,4]
    return x+h*(v-h*(b*.5+h*j/6)), v-h*(b+.5*h*j), b+j*h,j

@njit(cache=True)
def low(g,u,a,j,dt):
    # g' = u + a t + .5 j t^2. Include both endpoints, then every interior stationary point.
    val=min(g,g+dt*(u+dt*(a*.5+dt*j/6.)))
    if j==0.:
        if a!=0.:
            t=-u/a
            if 0.<t<dt:val=min(val,g+t*(u+.5*a*t))
    else:
        disc=a*a-2*j*u
        if disc>=0.:
            q=-(a+math.copysign(math.sqrt(disc),a))
            if q!=0.:
                for t in (q/j,2*u/q):
                    if 0.<t<dt:val=min(val,g+t*(u+t*(a*.5+t*j/6.)))
    return val

@njit(cache=True)
def clearance(P,npseg,Q,nqseg,g,until=math.inf):
    # No timestep integration. Free trajectories determine the existence of any contact.
    i=0;k=0;t=0.;ans=g
    while (i<npseg or k<nqseg) and t<until:
        ta=P[i+1,0] if i<npseg else math.inf
        tb=Q[k+1,0] if k<nqseg else math.inf
        te=min(ta,tb,until)
        x,v,b,j=state(P,i,t)
        y,w,c,u=state(Q,k,t)
        ans=min(ans,low((x-y)+g,v-w,c-b,u-j,te-t))
        t=te
        if ta<=t:i+=1
        if tb<=t:k+=1
    return ans

@njit(cache=True)
def make_profile(P,v,start,lo,hi,mode,q,J):
    # q is a monotone strength parameter. For a rate, interpolate b.
    # For a switch, interpolate the full time horizon to the moderate stop.
    if mode==0:
        b=lo+q*(hi-lo)
        return build(P,v,start,b,b,0.,J)
    T=stop_lo(v,lo,J)
    s=(1.-q)*T
    return build(P,v,start,lo,hi,s,J)

@njit(cache=True)
def stop_lo(v,lo,J):
    if J==0.:return v/lo
    if v<=(lo*lo)/(2*J):return math.sqrt(2*v/J)
    return v/lo+.5*lo/J

@njit(cache=True)
def make_k(P,v,start,lo,hi,mode,k,K,grid,J,clock):
    if clock>0.:
        # k=0 means never escalate. k=K means full braking at onset.
        s=clock*(K-k)
        return build(P,v,start,lo,hi,s,J)
    y=normalized_level(k,K,grid,lo,hi)
    if mode==0:
        b=1./((1-y)/lo+y/hi)
        return build(P,v,start,b,b,0.,J)
    return make_profile(P,v,start,lo,hi,mode,math.sqrt(y),J)

@njit(cache=True)
def event(gaps,speeds,lags,lo,hi,mode,K=0,grid=0,J=0.,clock=0.,tol=1e-9,leader_rate=0.):
    """Feasible prefix length, whether first rejected link already fails by response,
    chosen strength coordinates (k for finite levels, interpolation parameter otherwise).
    For arbitrary speeds, fixed clocks, nonzero slew, all movements start at the same global time.
    """
    n=len(gaps)
    P=np.zeros((9,5));Q=np.zeros((9,5))
    base=lo if leader_rate==0. else leader_rate
    m=build(P,speeds[0],0.,base,base,0.,J)
    t=0.; plan=np.full(n+1,np.nan);plan[0]=0.
    for i in range(n):
        g=gaps[i];v=speeds[i+1];t+=lags[i]
        # strongest test first
        l=build(Q,v,t,hi,hi,0.,J)
        if clearance(P,m,Q,l,g)<=tol:
            return i,clearance(P,m,Q,l,g,t)<=tol,plan
        if K or clock>0.:
            kk=K
            if clock>0.: kk=int(math.ceil(stop_lo(v,lo,J)/clock))
            a=0;z=kk
            while a<z:
                k=(a+z)//2
                l=make_k(Q,v,t,lo,hi,mode,k,kk,grid,J,clock)
                if clearance(P,m,Q,l,g)>tol:z=k
                else:a=k+1
            l=make_k(Q,v,t,lo,hi,mode,a,kk,grid,J,clock)
            plan[i+1]=float(a)
        else:
            l=make_profile(Q,v,t,lo,hi,mode,0.,J)
            chosen=0.
            if clearance(P,m,Q,l,g)<=tol:
                left=0.;right=1.
                for j in range(51):
                    meas=.5*(left+right)
                    l=make_profile(Q,v,t,lo,hi,mode,meas,J)
                    if clearance(P,m,Q,l,g)>tol:right=meas
                    else:left=meas
                chosen=right
                l=make_profile(Q,v,t,lo,hi,mode,chosen,J)
            plan[i+1]=chosen
        if clearance(P,m,Q,l,g)<=tol-1e-11:raise RuntimeError("accepted unsafe pair")
        P,Q=Q,P
        m=l
    return n,False,plan

@njit(cache=True)
def bulk(g,v,r,lo,hi,mode,K,grid,J,clock,tol=1e-9,leader_rate=0.):
    p=np.empty(len(g),np.int16);pre=np.zeros(len(g),np.bool_)
    for j in range(len(g)):
        p[j],pre[j],_=event(g[j],v[j],r[j],lo,hi,mode,K,grid,J,clock,tol,leader_rate)
    return p,pre

@njit(cache=True)
def bulk_res(g,v,r,lo,hi,mode,K,grid,tol=1e-12):
    p=np.empty(len(g),np.int16)
    for j in range(len(g)):
        p[j],_=reserve(g[j],v[j],r[j],lo,hi,mode,K,grid,tol)
    return p

