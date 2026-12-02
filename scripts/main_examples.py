"""Reproduce the two main tables and all three panels of Figure 1.
Run: python scripts/main_examples.py (NumPy, CPU PyTorch). No training/network access.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,itertools,json,math,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'inputs'))
import counterfactual_credit as cc
T=1.
ETA=.1
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def compare(a,b):
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape,(a.shape,b.shape)
    err=float(np.abs(a-b).max())
    assert err<2e-13,(a,b,err)
    return err
def geom(J,y):
    a=J[y];d=a-J
    return {'rows':J.tolist(),'target_defect':float(max(0.,-(d@d.T).min())),
            'min_closed_cone_slack':float(min(np.delete(d@a,y)))}
def trace(J,x,y,N):
    J=torch.tensor(J,dtype=torch.float64,device="cpu");theta=torch.tensor(x,dtype=J.dtype)
    K=len(J);bank=torch.eye(K,dtype=J.dtype); eligible=torch.ones((1,K),dtype=torch.bool)
    valid=torch.ones(1,dtype=torch.bool); slots=torch.arange(K)[None]
    history=[];errors=[]
    for n in range(N+1):
        theta=theta.detach().requires_grad_();u=(J@theta)[None];wi=u.argmax(-1);w=int(wi.item())
        raw=u.detach()[0];rivals=(raw[y]-raw);ix=torch.arange(K)!=y
        s=torch.sigmoid(raw/T);s=s*(1-s)/T
        group=cc.RoutingGroup(torch.tensor([0]),slots,eligible,(K,),(u[:,None,:],),(valid[:,None],),(wi,),wi)
        read=cc.CounterfactualTransport((group,),bank[wi],T).read(bank[None],u,wi,valid,T,candidate_valid=eligible)
        assert torch.equal(read,bank[wi]); loss=.5*((read-bank[y])**2).sum()
        entry=dict(n=n,theta=theta.detach().tolist(),scores=raw.tolist(),winner=w,hard_loss=float(loss.detach()),slopes=s.tolist(),rival_margins=rivals.tolist(),worst_margin=float(rivals[ix].min()))
        history.append(entry)
        if w==y or n==N:break
        grad,=torch.autograd.grad(loss,theta)
        error=float(torch.max(torch.abs(grad-(s[w]*J[w]-s[y]*J[y]))));errors.append(error);assert error<2e-14
        theta=theta-ETA*grad
    return dict(target=y,theta0=x.tolist(),states=history,gradient_max_abs=max(errors,default=0.),first_correct_step=next((i['n'] for i in history if i['winner']==y),None),**geom(J.numpy(),y))
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    inp=ROOT/'inputs';assets={k:sha(inp/k) for k in ('archived_rank_deficient_cpu.json','archived_source_bound_theorem_witness.json','counterfactual_credit.py')}
    assert assets['counterfactual_credit.py']=='691d860eea488b9aaaaf619689e673ff4a6ebe55a1d048d82c9ee27a65cc54a9'
    assert assets['archived_rank_deficient_cpu.json']=='101f25cf5f9f9e3e24a300419ec5ec792231010eb40a5b48d3d2dbafc7271ecd'
    assert assets['archived_source_bound_theorem_witness.json']=='7e3200e959c1462fef579ee75e11b5e44fc483e7c5a5ab510981be7752a0ea74'
    ref_rank=json.loads((inp/'archived_rank_deficient_cpu.json').read_text())['flat_cube']
    ref_read=json.loads((inp/'archived_source_bound_theorem_witness.json').read_text())['cases']
    V=np.array(list(itertools.product([-1.,1.],repeat=2)));compare(V,ref_rank['vertex_order']); y=2
    table1={};err1=[]
    for name,G in [('diagonal',np.diag([1.5,.5])),('coupled',np.array([[1.,.5],[.5,1.]]))]:
        R=np.linalg.cholesky(G);J=V@R;x=np.linalg.solve(R,[.001,.001]);z=trace(J,x,y,1);a,b=z['states']
        w=a['winner'];idx=np.arange(4);new_rival=int(np.argmax(np.where(idx==y,-np.inf,b['scores'])))
        gain=b['rival_margins'][w]-a['rival_margins'][w]
        H=J@J.T;e=np.linalg.eigvalsh(H)
        info=dict(u=a['scores'],u_next=b['scores'],slope=a['slopes'],target=y,old_rival=w,new_rival=new_rival,m0=a['worst_margin'],m1=b['worst_margin'],old_pair_gain=gain,spectrum=e.tolist(),rank=int(np.linalg.matrix_rank(H)))
        for k in info:err1.append(compare(info[k],ref_rank['same_spectrum_comparison'][name][k]))
        table1[name]=dict(**info,gram=H.tolist(),R=R.tolist(),theta0=x.tolist(),gradient_max_abs=z['gradient_max_abs'])
    A=np.array([[1.,0.],[1.,1.],[-1.,0.],[-1.,-1.]])
    h=math.sqrt(3)/2
    hex_=np.array([[1.,0.],[.5,h],[-.5,h],[-1.,0.],[-.5,-h],[.5,-h]])
    cases={};err2=[]
    for name,J,x,N in [('sharp_boundary',A,[0.,1e-9],10),('regular_hexagon',hex_,[.5e-6,h*1e-6],100),('radial_failure_prefix',np.array([[1.,0.],[2.,1.],[-1.,0.],[-2.,-1.]]),[4.,0.],20)]:
        r=trace(J,np.array(x),0,N);a=r['states'];obs=dict(margins=[v['worst_margin'] for v in a],winners=[v['winner'] for v in a],initial_slopes=a[0]['slopes'],first_step_loss=a[0]['worst_margin']-a[1]['worst_margin'],radial_min=r['min_closed_cone_slack'],max_gradient_error=r['gradient_max_abs'],steps=len(a)-1,K=len(J),target=0,defect=max(geom(J,i)['target_defect'] for i in range(len(J))))
        for k in obs:err2.append(compare(obs[k],ref_read[name][k]))
        cases[name]=dict(**r,first_step_loss=obs['first_step_loss'],supremal_loss=ETA*r['target_defect']/(4*T))
    square=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
    panelA={}
    for name,J in [('square',square),('hexagon',hex_)]:
        d=J[1]-J[0];b=J[-1]-J[0];angle=math.degrees(math.acos((d@b)/(np.linalg.norm(d)*np.linalg.norm(b))))
        panelA[name]=dict(**geom(J,0),neighbor_angle_degrees=angle,winning_cone_half_angle_degrees=180/len(J),target=0)
        compare([angle,panelA[name]['target_defect']],[90.,0.] if name=='square' else [120.,.5])
    hist=cases['sharp_boundary']['states']
    panelB=dict(n=[v['n'] for v in hist],selected_slot_one_based=[v['winner']+1 for v in hist],worst_margin=[v['worst_margin'] for v in hist],against_slot_2=[v['rival_margins'][1] for v in hist],against_slot_4=[v['rival_margins'][3] for v in hist])
    compare(panelB['against_slot_2'],[-1e-9,.024999999,.000003904842822546883])
    compare(panelB['against_slot_4'],[1e-9,-.024999999,.09998828347153237])
    P=np.eye(3)-np.ones((3,3))/3;H=P@np.diag([1.,1.,100.])@P
    rows=[dict(y=y,j=j,w=w,A=float(H[y,y]-H[j,y]),D=float(H[y,w]-H[j,w])) for y in range(3) for j in range(3) if j!=y for w in range(3) if w!=y]
    pos=[r for r in rows if r['D']>1e-13];assert len(pos)==2
    q=min(r['A']/r['D'] for r in pos);compare(q,34/33)
    def phi(x,K):return (math.cosh(x/2)/math.cosh(x/(2*(K-1))))**2
    lo,hi=0.,.6
    for _ in range(60):
        m=(lo+hi)/2
        if phi(m,3)<q: lo=m
        else:hi=m
    cutoff=(lo+hi)/2;compare(cutoff,.40067855555310333)
    grid=np.linspace(0,.6,42)
    panelC=dict(H=H.tolist(),cone_rows=rows,positive_D_rows=pos,score_range=grid.tolist(),curve={str(k):[phi(x,k) for x in grid] for k in (2,3,8)},q=q,critical_B_over_T=cutoff,shaded_condition='K=3 example only: B/T <= critical_B_over_T',plot_ordinate='Phi_K - 1; axis labels show Phi_K')
    out=dict(dtype='CPU float64; one thread',parameters=dict(T=T,eta=ETA,slot_indices='zero-based unless explicitly one-based',tie_break='first maximum',bank='identity',bias=0),inputs_sha256=assets,Table_1=table1,Table_2={k:cases[k] for k in ('sharp_boundary','regular_hexagon')},main_text_error_prefix=cases['radial_failure_prefix'],Figure_1A=panelA,Figure_1B=panelB,Figure_1C=panelC,replay_vs_archive=dict(absolute_tolerance=2e-13,Table_1_max_abs=max(err1),read_cases_max_abs=max(err2),historical_comparison='all archived numeric fields of the two isospectral cases and three archived READ traces; independent checks of vector-figure annotations'))
    dest=ROOT/'results'/'main_examples.json';dest.parent.mkdir(exist_ok=True);dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out['replay_vs_archive']))
if __name__=='__main__':main()
