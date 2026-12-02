#!/usr/bin/env python3
"""Replay the affine single-query READ and invariant-region experiments (CPU only).
Run: python scripts/s34.py  (paths are relative to the script, not the current directory).
"""
import os
for _k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MPLBACKEND']='Agg'
import sys,math,json,hashlib,importlib.util,platform
from pathlib import Path
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'s34.json'
FIG=ROOT/'figures'/'invariant_region.pdf'
DT=torch.float64
def sha(x): return hashlib.sha256(x.read_bytes()).hexdigest()
def load_frozen():
    p=ROOT/'inputs'/'counterfactual_credit.py'
    info=json.loads((ROOT/'inputs'/'frozen_read_provenance.json').read_text())
    assert sha(p)==info['extracted_module_sha256']=='691d860eea488b9aaaaf619689e673ff4a6ebe55a1d048d82c9ee27a65cc54a9'
    spec=importlib.util.spec_from_file_location('aml_frozen_read',p)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    spec.loader.exec_module(mod);return mod,info

def slope(z,T):
    return 1/(4*T*np.cosh(z/(2*T))**2)

def f_bound(J,y,x,eta,T):
    # Theorem 2: explicit valid certificate g for this particular fixed geometry.
    g=J[y]/np.linalg.norm(J[y]);others=np.arange(len(J))!=y
    delta=J[y]-J[others];rad=delta@J[y];L=float(np.linalg.norm(delta,axis=1).max())
    c=float((delta@g).min());R=float(np.linalg.norm(J,axis=1).max())
    assert rad.min()>0 and c>0
    a=eta/(4*T); A=2*np.linalg.norm(x)/c+a*L*L/(c*c);C=np.sqrt(x@x+a*L*L*A)
    B=A*math.expm1(L*C/T);M=R*(C+B*np.linalg.norm(J[y]))
    return dict(g=g.tolist(),exposure_margin_along_g=c,radial_margins=rad.tolist(),L=L,R=R,a=a,A_star=A,C=C,B_star=B,M=M,
                bound_before_floor=A/(eta*slope(M,T)),bound=math.floor(A/(eta*slope(M,T))))

def run_read(mod,J,y,x0,eta,T,n,stop_at_correct,details):
    A=torch.tensor(J,dtype=DT,device='cpu');K=len(A);I=torch.eye(K,dtype=DT)
    available=torch.ones(1,K,dtype=torch.bool);valid=torch.ones(1,dtype=torch.bool);ids=torch.arange(K)[None]
    x=torch.tensor(x0,dtype=DT);trace=[];grad_err=upd_err=0.
    for i in range(n+1):
        x=x.detach().requires_grad_();u=(A@x)[None];w=u.argmax(-1);wi=w.item()
        group=mod.RoutingGroup(torch.tensor([0]),ids,available,(K,),(u[:,None,:],),(valid[:,None],),(w,),w)
        tr=mod.CounterfactualTransport((group,),I[w],T)
        read=tr.read(I[None],u,w,valid,T,candidate_valid=available)
        assert torch.equal(read,I[w]); hard=.5*(read-I[y:y+1]).square().sum()
        scores=u.detach()[0].numpy(); z=x.detach().numpy();m=float(scores[y]-np.max(np.delete(scores,y)))
        row=[i,wi,m,float(hard.detach())]
        if details:
            # 1-sigma(z)=1/(1+exp(z)); avoids subtraction of two numbers close to one.
            gap=float(1/(1+np.exp(scores[y]/T))-1/(1+np.exp(scores[wi]/T)))
            row.extend([float(z[0]),float(z[1]),float(scores[y]),float(scores[1]-scores[y]),gap])
        trace.append(row)
        if i==n or (stop_at_correct and wi==y):break
        grad,=torch.autograd.grad(hard,x)
        actual=(x.detach()-eta*grad).numpy()
        expected=slope(scores[wi],T)*J[wi]-slope(scores[y],T)*J[y]
        grad_err=max(grad_err,float(np.abs(grad.numpy()-expected).max()))
        upd_err=max(upd_err,float(np.abs(actual-(z-eta*expected)).max()))
        assert grad_err<1e-13 and upd_err<1e-13
        x=torch.from_numpy(actual)
    return dict(trace=trace,first_correct=next((r[0] for r in trace if r[1]==y),None),max_gradient_error=grad_err,max_parameter_update_error=upd_err)

def patch_suite(mod):
    # Four direction-labelled orthonormal bank entries: top, bottom, left, right.
    sr=np.array([1,1,-1,-1],dtype=float)[:,None]
    sc=np.array([1,1,-1,-1],dtype=float)[None,:]
    qs=[(.75,.125),(-.75,.125),(.125,.75),(.125,-.75),(.5,.375),(-.5,-.375),(.375,-.5),(-.375,.5)]
    starts=np.array([[-.45,-.35],[-.2,.35],[0.,0.]])
    eta=.4;T=1.
    patches=[]
    for h,v in qs:
        I=.5+.5*(h*sr+v*sc)
        q=np.array([I[:2].mean()-I[2:].mean(),I[:,:2].mean()-I[:,2:].mean()])
        assert np.array_equal(q,[h,v]) and 0<=I.min() and I.max()<=1
        # The target is computed from measured contrast; it enters the reconstruction loss only.
        y=int(np.argmax([q[0],-q[0],q[1],-q[1]]))
        J=np.array([[h,0.],[-h,0.],[0.,v],[0.,-v]])
        assert np.linalg.matrix_rank(J)==2 and np.allclose(J.sum(axis=0),0)
        obs=[]
        for x in starts:
            bound=f_bound(J,y,x,eta,T)
            r=run_read(mod,J,y,x,eta,T,min(300,bound['bound']),True,False)
            assert r['first_correct'] is not None and r['first_correct']<=bound['bound']
            obs.append(dict(x0=x.tolist(),certificate=bound,**r))
        H=J@J.T
        patches.append(dict(pixels=I.tolist(),q=q.tolist(),y=y,rows=J.tolist(),gram=H.tolist(),target_closed_cone_gaps=(H[y,y]-np.delete(H[y],y)).tolist(),starts=obs))
    return dict(T=T,eta=eta,bank='I_4',bias=[0]*4,slot_order=['top','bottom','left','right'],tie_rule='first maximum in displayed order',
       trace_columns=['n','winner_zero_based','worst_target_margin','hard_read_loss'],patches=patches)

def table_rows(s3):
    dst=ROOT/'tables'/'s3_table_rows.tex';dst.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for p in s3['patches']:
        q1,q2=p['q'];label=s3['slot_order'][p['y']]
        cells=[f"${q1:g}$",f"${q2:g}$",label] + [f"{r['first_correct']} / {r['certificate']['bound']}" for r in p['starts']]
        rows.append(" & ".join(cells)+" "+chr(92)*2)
    dst.write_text(chr(10).join(rows)+chr(10));return dst

def invariant(mod):
    J=np.array([[1.,0.],[2.,1.],[-1.,0.],[-2.,-1.]])
    y=0;v=1;G=3.;T=1.;eta=.1;N=4096;x0=np.array([4.,0.])
    b=J[v]-J[y];R1=float(np.abs(J@b).max());R2=float(np.abs(J@J[y]).max());rho=4*math.exp(-G/T)
    c1=b@J[y]-rho*R1;c2=J[y]@J[y]-rho*R2
    assert min(c1,c2)>0
    r=run_read(mod,J,y,x0,eta,T,N,False,True)
    arr=np.array(r['trace'])
    assert r['first_correct'] is None and np.all(arr[:,3]==1) and np.all(arr[:,6]>=0) and np.all(arr[:,7]>=G)
    assert np.min(np.diff(arr[:,6]))>0 and np.min(np.diff(arr[:,7]))>0
    return dict(T=T,eta=eta,steps=N,G=G,y=y,v=v,J=J.tolist(),x0=x0.tolist(),rho_bound=rho,max_abs_b_dot_ai=R1,max_abs_ay_dot_ai=R2,
        increment_coefficients=dict(gap=c1,target=c2),trace_columns=['n','winner_zero_based','worst_target_margin','hard_read_loss','theta_1','theta_2','target_score','rival_minus_target_score','sigmoid_gap'],
        smallest_observed_increment=dict(gap=np.diff(arr[:,7]).min(),target=np.diff(arr[:,6]).min()),**r)

def draw(e):
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,
        'axes.labelsize':8.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.65})
    t=np.array(e['trace']);n=t[:,0]; teal='#116b6a'; red='#973e27'; navy='#224863'
    f,axs=plt.subplots(2,2,figsize=(7.1,4.35),layout='constrained')
    def axis(ax,title,x,y):
        ax.set_title(title,loc='left',fontweight='bold',pad=5);ax.set_xlabel(x);ax.set_ylabel(y)
    ax=axs[0,0];lo=2.3;hi=math.ceil(t[-1,4]+.3);x=np.linspace(lo,hi,200);edge=e['G']-x
    ax.fill_between(x,np.clip(edge,-1,1),1,color='#dfeee9');ax.plot(x,edge,color='#709284',lw=.8,ls='--')
    ax.plot(t[:,4],t[:,5],c=navy,lw=1.6);ax.scatter(t[[0,-1],4],t[[0,-1],5],s=22,c=['white',navy],edgecolors=navy,zorder=4)
    ax.text(hi-.2,.65,r'$\mathcal{E}_3$',ha='right',color=teal);ax.text(2.42,-.75,'outside',color='#777777',fontsize=7.5);ax.set(xlim=(lo,hi),ylim=(-1,1))
    axis(ax,'(a) Parameter path',r'$\theta_1$',r'$\theta_2$')
    ax=axs[0,1];ax.plot(n,t[:,6],color=navy,lw=1.5);axis(ax,'(b) Target score','Update $n$',r'$u_y$')
    ax=axs[1,0];ax.plot(n,t[:,8],color=teal,lw=1.5);ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useMathText=True);axis(ax,'(c) Surrogate loss','Update $n$',r'$\ell$')
    ax=axs[1,1];ax.plot(n,t[:,3],color=red,lw=1.5);ax.set(ylim=(-.06,1.3),yticks=[0,.5,1.]);axis(ax,'(d) Hard reconstruction loss','Update $n$',r'$\|v_w-v_y\|^2/2$')
    for ax in (axs[0,1],axs[1,0],axs[1,1]): ax.set_xlim(0,n[-1]); ax.set_xticks([0,1024,2048,3072,4096])
    f.savefig(FIG,metadata={'Title':'A forward-invariant error region','Creator':'Matplotlib','CreationDate':None,'ModDate':None});plt.close(f)

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_default_dtype(DT)
    mod,info=load_frozen();s3=patch_suite(mod);s4=invariant(mod)
    OUT.parent.mkdir(exist_ok=True,parents=True);FIG.parent.mkdir(exist_ok=True,parents=True)
    draw(s4);table=table_rows(s3); runs=[r for p in s3['patches'] for r in p['starts']]
    summary=dict(queries=len(s3['patches']),traces=len(runs),wrong_initial=sum(r['first_correct']>0 for r in runs),
        first_correct_range=[min(r['first_correct'] for r in runs),max(r['first_correct'] for r in runs)],
        max_gradient_error=max(r['max_gradient_error'] for r in runs),max_parameter_update_error=max(r['max_parameter_update_error'] for r in runs))
    results=dict(runtime=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__,device='CPU',dtype='float64',threads=1),
        frozen_read=info,script_sha256=sha(Path(__file__)),S3=s3,S3_summary=summary,S4=s4,artifacts={'figures/invariant_region.pdf':{'sha256':sha(FIG),'source':'S4.trace','generator':'scripts/s34.py:draw','parameters':'S4.{x0,G,y,v,J,eta,T,steps}'},'tables/s3_table_rows.tex':{'sha256':sha(table),'source':'S3.patches[*].starts[*].{first_correct,certificate.bound}','parameters':'S3.{eta,T,patches[*].q,patches[*].starts[*].x0}'}})
    OUT.write_text(json.dumps(results,indent=None,separators=(',',':'),allow_nan=False,ensure_ascii=False)+'\n')
    print(summary)
    for p in s3['patches']: print(p['q'],p['y'],[(r['first_correct'],r['certificate']['bound']) for r in p['starts']])
    print('Invariant region',s4['increment_coefficients'],'last iterate',s4['trace'][-1])

if __name__=='__main__': main()
