"""Walking quality from hipan_low_node logs, no LiDAR needed: tracking per direction (leg odometry of the loaded feet + gyro),
tilt, torque, yaw drift. Foot slip is not visible to leg odometry.

    python3 analyze_walk_log.py logs/live/hipan_low_<time>.bin [...]
"""
import sys

import numpy as np
from read_hipan_log import load
sx=np.array([1,1,-1,-1]); sy=np.array([1,-1,1,-1])
def fk(q):
    h,t,c=q[:,0:4],q[:,4:8],q[:,8:12]
    x=-.213*np.sin(t)-.213*np.sin(t+c); z=-.213*np.cos(t)-.213*np.cos(t+c); y=sy*.0955
    return np.stack([x+sx*.1934, y*np.cos(h)-z*np.sin(h)+sy*.0465, y*np.sin(h)+z*np.cos(h)],-1)
def rows(path):
    d=load(path); t=d['t']-d['t'][0]; q=d['q'].astype(float); p=fk(q)
    e=1e-4; pd=(fk(q+e*d['dq'])-fk(q-e*d['dq']))/(2*e)
    w=d['obs'][:,42:45].astype(float)/.25
    c=d['obs'][:,36:40]>.5
    v=-(pd+np.cross(w[:,None,:],p))
    n=c.sum(1); vb=(v*c[...,None]).sum(1)/np.maximum(n,1)[:,None]; vb[n==0]=np.nan
    r,pi=d['rpy'][:,0],d['rpy'][:,1]
    # foot height in gravity-aligned frame
    z=-np.sin(pi)[:,None]*p[...,0]+np.cos(pi)[:,None]*(np.sin(r)[:,None]*p[...,1]+np.cos(r)[:,None]*p[...,2])
    return d,t,p,vb,w,c,z
def smooth(x,k=25):
    m=np.isfinite(x); return np.convolve(np.where(m,x,0),np.ones(k),'same')/np.maximum(np.convolve(m,np.ones(k),'same'),1)
if __name__=='__main__':
  for path in sys.argv[1:]:
    d,t,p,vb,w,c,z=rows(path); P=d['state']==3; cmd=d['obs'][:,57:60]
    print('=====',path.split('/')[-1],'policy %.0f s'%(P.sum()*.02))
    if P.sum()<50: continue
    sv=np.stack([smooth(vb[:,0]),smooth(vb[:,1]),smooth(w[:,2])],1); sc=np.stack([smooth(cmd[:,i]) for i in range(3)],1)
    # steady: smoothed cmd equals cmd over the window
    for i,n in enumerate(['vx','vy','wz']):
        for sg in (1,-1):
            o=[j for j in range(3) if j!=i]
            th=.2 if i<2 else .4
            m=P&(sg*sc[:,i]>th)&(np.abs(sc[:,i]-cmd[:,i])<.08)
            solo=m&(np.abs(sc[:,o])<.12).all(1)
            for lab,k in (('all',m),('solo',solo)):
                if k.sum()>25: print('  %s%s %-4s %5.1fs cmd %.2f meas %.2f ratio %.0f%%  est %.2f'%(n,'+' if sg>0 else '-',lab,k.sum()*.02,sc[k,i].mean(),sv[k,i].mean(),100*sv[k,i].mean()/sc[k,i].mean(), d['est'][k,i].mean() if i<2 else np.nan))
    mv=P&(np.abs(sc).max(1)>.15); st=P&(np.abs(sc).max(1)<.02)
    for lab,k in (('move',mv),('stand',st)):
        if k.sum()<25: continue
        tr=np.degrees(d['rpy'][k]); a=d['action']; jit=np.abs(np.diff(a,axis=0,prepend=a[:1]))[k].mean()
        print('  %-5s %5.1fs roll std %.1f max %.0f pitch mean %.1f std %.1f min %.0f max %.0f h %.3f tau rms %.1f max %.0f  |dq|max %.0f action step %.3f gyro xy rms %.2f'%(lab,k.sum()*.02,tr[:,0].std(),abs(tr[:,0]).max(),tr[:,1].mean(),tr[:,1].std(),tr[:,1].min(),tr[:,1].max(),np.nanmedian(-z[k].min(1)),np.sqrt((d['tau_est'][k]**2).mean()),abs(d['tau_est'][k]).max(),abs(d['dq'][k]).max(),jit,np.sqrt((w[k,:2]**2).mean())))
