"""Hand-scale examples for the constant and one-switch link tests."""
import numpy as np
from kinematics import critical, reserve
def thresholds(h,v,lag,mode,a=3.,b=7.):
    x=0.
    B=v*(1/a-1/b)/2
    trace=[]
    for hi in h:
        cutoff=critical(x,B,hi,lag,mode)
        trace.append(cutoff)
        if cutoff>=B:break
        x=max(0.,cutoff)
    prefix=reserve(v*np.array(h),v,np.full(len(h),lag),a,b,mode,0,0)[0]
    return B,prefix,trace
if __name__=='__main__':
    for h,answers,values in [([.50,.16],(1,2,2),(2.0625,1.86245,1.34)),
                             ([.50,.50,.50,.65],(4,3,4),(1.85,2.13125,1.85))]:
        print('Net gaps in s',h)
        for k,name in enumerate(('constant','one switch','endpoint only')):
            B,p,trace=thresholds(h,21.,1.,k)
            assert p==answers[k] and abs(trace[-1]-values[k])<1.e-12
            print('  %-14s  thresholds (s) %36s   B=%.1f s   survives %d/%d'%(
                    name,str([round(t,6) for t in trace]),B,p,len(h)))

