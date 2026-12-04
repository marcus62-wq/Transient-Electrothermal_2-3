"""Reproduces the MOL-BDF reference cases, the corrected ETC comparison (Eq. 64), Figs. 9 and 17-19.
Run: python3 verification_ETC_heatmap.py"""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
rc=0.338e-3; rins=0.600e-3; rho=1.724e-8; aT=3.93e-3; Tref=20.0
cc=3.40e6; cins=2.245e6; lc=386.0; G12=0.26; Gs=0.10707
Ac=np.pi*rc**2; Rel=rho/Ac; Rth=1/(lc*Ac)
C=cc*Ac+cins*np.pi*(rins**2-rc**2)
def kn(n): return 1.0 if n==1 else 1+0.18*(n-1)
def run(I,L=1.5,Te=25.0,Nz=121,toff=250,tf=500,n=None,t_eval=None):
    I=np.array(I,float); n=len(I); Genv=Gs/kn(n); dz=L/(Nz-1)
    def rhs(t,y):
        T=y.reshape(n,Nz-2); Tf=np.full((n,Nz),float(Te)); Tf[:,1:-1]=T
        cur=I if t<toff else 0*I
        lap=(Tf[:,2:]-2*Tf[:,1:-1]+Tf[:,:-2])/(Rth*dz**2)
        P=(cur**2)[:,None]*Rel*(1+aT*(T-Tref))
        cpl=G12*(T.sum(0)[None,:]-n*T)
        return ((lap+P-Genv*(T-Te)+cpl)/C).ravel()
    if t_eval is None: t_eval=np.linspace(0,tf,1001)
    s=solve_ivp(rhs,(0,tf),np.full(n*(Nz-2),float(Te)),method='BDF',rtol=1e-7,atol=1e-9,t_eval=t_eval)
    T=np.full((n,Nz,len(s.t)),float(Te)); T[:,1:-1,:]=s.y.reshape(n,Nz-2,-1)
    return s.t,np.linspace(0,L,Nz),T
lins=0.20; Rcs=np.log(rins/rc)/(2*np.pi*lins)
Cc=cc*Ac; Ci=cins*np.pi*(rins**2-rc**2)
def lumped(I,Te=25.0):   # MOL with adiabatic ends + uniform excitation = single node per cable
    I=np.array(I,float); n=len(I); G=Gs/kn(n)
    def rhs(t,T):
        cur=I if t<250 else 0*I
        return (cur**2*Rel*(1+aT*(T-Tref))-G*(T-Te)+G12*(T.sum()-n*T))/C
    s=solve_ivp(rhs,(0,500),np.full(n,Te),method='BDF',rtol=1e-9,atol=1e-11,t_eval=np.linspace(0,500,1001))
    return s.t,s.y
def etc(I,Te=25.0,consistent=False):
    I=np.array(I,float); n=len(I); G=Gs/kn(n)
    if consistent: G=1/(1/G-Rcs)
    def rhs(t,y):
        Tc,Ts=y[:n],y[n:]; cur=I if t<250 else 0*I
        q=cur**2*Rel*(1+aT*(Tc-Tref)); f=(Tc-Ts)/Rcs
        return np.r_[(q-f)/Cc,(f-G*(Ts-Te)+G12*(Ts.sum()-n*Ts))/Ci]
    s=solve_ivp(rhs,(0,500),np.full(2*n,Te),method='DOP853',rtol=1e-9,atol=1e-11,t_eval=np.linspace(0,500,1001))
    return s.t,s.y[:n]
def steady_max(model,I,Te=25.0,**kw):
    # steady state by long integration approx: solve linear system directly
    I=np.array(I,float); n=len(I); G=Gs/kn(n)
    if model=='mol':
        A=np.diag(G+n*G12-I**2*Rel*aT*np.ones(n))-G12*np.ones((n,n))+np.diag(G12*np.ones(n))*0
        A=-G12*np.ones((n,n)); A+=np.diag(np.full(n,G+n*G12)-I**2*Rel*aT)
        b=I**2*Rel*(1-aT*Tref)+G*Te
        return np.linalg.solve(A,b).max()
    else:
        if kw.get('consistent'): G=1/(1/G-Rcs)
        # unknowns Tc (n), Ts(n)
        M=np.zeros((2*n,2*n)); b=np.zeros(2*n)
        for i in range(n):
            M[i,i]=1/Rcs-I[i]**2*Rel*aT; M[i,n+i]=-1/Rcs; b[i]=I[i]**2*Rel*(1-aT*Tref)
            M[n+i,i]=-1/Rcs; M[n+i,n+i]=1/Rcs+G+(n-1)*G12
            for j in range(n):
                if j!=i: M[n+i,n+j]=-G12
            b[n+i]=G*Te
        return np.linalg.solve(M,b)[:n].max()
def ampacity(model,pattern,**kw):
    f=lambda x: steady_max(model,np.array(pattern)*x,**kw)-105
    return brentq(f,1,14)
cases={'1':[1],'5':[1,1,0],'7':[1]*7}
plt.rcParams.update({'font.size':13,'font.weight':'bold','axes.labelweight':'bold','axes.labelsize':15,'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':11})
cols=['tab:blue','tab:orange']
def etcfig(I,cables,fname):
    t,Tm=lumped(I); t,Te_=etc(I,consistent=True)
    fig,ax=plt.subplots(figsize=(8,5))
    for k,c in zip(cables,cols):
        ax.plot(t,Tm[k],'-',color=c,lw=2.2,label=f'MOL-BDF - Cable {k+1}')
        ax.plot(t,Te_[k],'--',color=c,lw=2.2,label=f'ETC - Cable {k+1}')
    ax.axvline(250,ls=':',color='gray',lw=1.2,label='Current switch-off')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Temperature (°C)'); ax.set_xlim(0,500)
    ax.grid(alpha=.35); leg=ax.legend(loc='upper right',prop={'weight':'bold','size':11})
    fig.tight_layout(); fig.savefig(fname,dpi=300); plt.close(fig)
    return t,Tm,Te_
r1=etcfig([10.],[0],'ETC_Case1.png')
r5=etcfig([10.,10.,0.],[0,2],'ETC_Case5.png')
r7=etcfig([10.]*7,[0],'ETC_Case7.png')
for name,(t,Tm,Te_),ks in (('1',r1,[0]),('5',r5,[0,2]),('7',r7,[0])):
    for k in ks:
        d=abs(Tm[k]-Te_[k]); print(name,k,'max MOL %.2f ETC %.2f maxdiff %.2f at t=%.1f'%(Tm[k].max(),Te_[k].max(),d.max(),t[d.argmax()]))
# heat map, two cables 10/0, L=0.2 m, Te=25
t,z,T=run([10,0],L=0.2,Te=25,t_eval=np.linspace(0,500,501))
t2,z2,T2=run([10,0],L=1.5,Te=25,t_eval=np.linspace(0,500,501))
fig=plt.figure(figsize=(13,9.5))
gs=fig.add_gridspec(2,2,height_ratios=[1,0.9])
vmin,vmax=25,T.max()
for k in range(2):
    ax=fig.add_subplot(gs[0,k])
    im=ax.pcolormesh(t,z*100,T[k],shading='auto',cmap='inferno',vmin=vmin,vmax=vmax)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Axial position z (cm)')
    ax.set_title(f'({"ab"[k]}) Cable {k+1} ({"10" if k==0 else "0"} A)',fontweight='bold')
    cb=fig.colorbar(im,ax=ax); cb.set_label('Temperature (°C)',fontweight='bold')
ax=fig.add_subplot(gs[1,:]); j=250
ax.plot(z*100,T[0,:,j],'-',color=cols[0],lw=2.2,label='Cable 1 (10 A), L = 0.2 m')
ax.plot(z*100,T[1,:,j],'-',color=cols[1],lw=2.2,label='Cable 2 (0 A), L = 0.2 m')
m=z2<=0.2
ax.plot(z2[m]*100,T2[0,m,j],'--',color=cols[0],lw=2,label='Cable 1 (10 A), L = 1.5 m (first 20 cm)')
ax.plot(z2[m]*100,T2[1,m,j],'--',color=cols[1],lw=2,label='Cable 2 (0 A), L = 1.5 m (first 20 cm)')
ax.set_xlabel('Axial position z (cm)'); ax.set_ylabel('Temperature (°C)'); ax.set_title('(c) Axial profiles at t = 250 s',fontweight='bold')
ax.grid(alpha=.35); ax.legend(loc='lower center',ncol=2,prop={'weight':'bold','size':11})
fig.tight_layout(); fig.savefig('MOL_Heatmap.png',dpi=300)
jm=np.argmin(abs(z-0.1))
print('L0.2 mid c1 %.2f c2 %.2f ; L1.5 mid c1 %.2f c2 %.2f'%(T[0,jm,j],T[1,jm,j],T2[0,60,j],T2[1,60,j]))
print('L0.2 max c1 %.2f c2 %.2f'%(T[0].max(),T[1].max()))
# distance from end where L=1.5 cable1 reaches 95% of mid rise at 250 s
r=(T2[0,:,j]-25)/(T2[0,60,j]-25); print('z95 %.3f m'%z2[np.argmax(r>0.95)])
