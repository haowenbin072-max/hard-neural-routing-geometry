"""Reproduce S1--S2: python3 scripts/s12.py (NumPy, Tectonic with TikZ)."""
import os
for library in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[library]='1'
import json, math, subprocess
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SEED=761903
ETA=0.1
T=1.
def slope(x):
    z=np.exp(-np.abs(x)/T)
    return z/((1+z)**2*T)
def phi(x,k):
    return (math.cosh(x/2)/math.cosh(x/(2*(k-1))))**2
def margin(u,y):
    return float(u[y]-max(np.delete(u,y)))
def step(H,u,y):
    w=int(np.argmax(u))
    up=u+ETA*(slope(u[y])*H[:,y]-slope(u[w])*H[:,w])
    initial=margin(u,y);final=margin(up,y)
    return dict(y=int(y),w=w,initial=initial,final=final,change=final-initial,loss=max(0.,initial-final),scores=u.tolist(),new_scores=up.tolist())
def eps(J,y):
    d=J[y]-J
    return max(0.,-float((d@d.T).min()))
def allrows(H,phi_):
    return [(float(H[y,y]-H[j,y]-phi_*(H[y,w]-H[j,w])),y,j,w) for y in range(len(H)) for j in range(len(H)) if j!=y for w in range(len(H)) if w!=y]
def centered(J):
    return J-J.mean(0)
def symmetry(rng):
    Jbase=np.array([[1.,1.,0.],[-1.,1.,0.],[1.,-1.,0.],[-1.,-1.,0.]])
    radii=np.exp(rng.uniform(math.log(.01),math.log(6),size=384))
    dirs=rng.normal(size=(len(radii),3))
    theta=dirs/np.linalg.norm(dirs,axis=1)[:,None]*radii[:,None]
    records=[]
    for lift in [0.,.001,.01,.1,.5]:
        raw=Jbase.copy();raw[3,2]=lift;J=centered(raw);H=J@J.T
        outcomes=[]
        for i,par in enumerate(theta):
            u=J@par; assert np.sum(u==max(u))==1
            ws=int(np.argmax(u))
            outcomes.append([step(H,u,y)['loss'] if y!=ws else None for y in range(4)])
        sample_max=max(x for row in outcomes for x in row if x is not None)
        defects=[eps(J,y) for y in range(4)]
        assert max(defects)==0
        witness=None
        if lift:
            d=1e-6;u_star=np.array([-1.,1/3-d,1/3+2*d,1/3-d])
            q=np.array([(u_star[0]-u_star[1])/2,(u_star[0]-u_star[2])/2,(u_star[3]+u_star[0]-u_star[1]-u_star[2])/lift])
            u=J@q
            obs=step(H,u,0)
            assert np.max(abs(u-u_star))<2e-15 and obs['w']==2 and obs['loss']>1e-3
            witness=dict(theta=q.tolist(),theta_norm=float(np.linalg.norm(q)),intended_scores=u_star.tolist(),**obs)
        else: assert sample_max==0.
        records.append(dict(lift=lift,rank=int(np.linalg.matrix_rank(J)),rows=J.tolist(),max_row_displacement=float(np.linalg.norm(J-Jbase,axis=1).max()),opposite_pair_residual=float(np.linalg.norm(J[0]+J[3])),reference_bound=ETA*max(defects)/(4*T),geometric_defects=defects,seeded_loss_by_parameter_and_target=outcomes,seeded_max=sample_max,constructed=witness,max_observed=max(sample_max,witness['loss'] if witness else 0)))
    return dict(seed=SEED,theta=theta.tolist(),all_targets=True,records=records)
def exposure():
    rec=[]
    for k in [.25,.1,.01,.001,0.,-.1]:
        C=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,1+k],[0.,-1-k]])
        y=4;g=np.array([0.,1.]); optimal=max(k,0.)
        # Projection of the target on its rivals' hull: edge midpoint for k>=0;
        # mixture of the top and bottom edge midpoints when k<0.
        if k>=0: weights=[0.,0.,.5,.5,0.,0.]
        else: weights=[-k/4,-k/4,(2+k)/4,(2+k)/4,0.,0.]
        p=np.array(weights)@C
        primal=min((C[y]-np.delete(C,y,0))@(g if k>0 else g*0))
        dual=np.linalg.norm(C[y]-p)
        assert abs(primal-optimal)<1e-14 and abs(dual-optimal)<1e-14
        gaps=[]
        for t in (1.,1e-4,1e-8):
            u=C@(t*g);gaps.append(dict(t=t,target_gap=margin(u,y),number_at_max=int(np.sum(u==max(u))),selected=int(np.argmax(u))))
        rec.append(dict(kappa=k,rows=C.tolist(),target=y,exposure_margin=float(primal),primal_direction=(g if k>0 else g*0).tolist(),convex_weights=weights,dual_distance=float(dual),score_gaps=gaps))
    return rec
def slice_test(rng):
    pos=np.array([[1.,0.,0.],[-.5,math.sqrt(3)/2,0.],[-.5,-math.sqrt(3)/2,0.],[0.,0.,math.sqrt(3)/2],[0.,0.,-math.sqrt(3)/2]])
    neg=np.array([[1.,2.],[-1.,2.],[1.,-2.],[-1.,-2.]])
    ret=[]
    for label,J in [('bipyramid',pos),('rectangle',neg)]:
        H=J@J.T; B=.5; sl,y,j,w=min(allrows(H,phi(B,len(H))))
        raw=rng.normal(size=(192,J.shape[1]));frac=rng.uniform(.05,1.,size=len(raw))
        theta=raw*(B*frac/np.max(abs(raw@J.T),axis=1))[:,None]
        changes=[]
        for q in theta:
            u=J@q;ws=int(np.argmax(u));assert sum(u==max(u))==1 and max(abs(u))<=B+1e-14
            changes.append([step(H,u,y)['change'] if y!=ws else None for y in range(len(J))])
        mn=min(x for row in changes for x in row if x is not None)
        assert mn>=-1e-14
        assert (sl>0)==(label=='bipyramid')
        ret.append(dict(geometry=label,rank=int(np.linalg.matrix_rank(J)),rows=J.tolist(),H=H.tolist(),B=B,phi=phi(B,len(J)),full_box_min_slack=sl,minimizing_row_zero_index=[y,j,w],change_by_parameter_and_target=changes,theta=theta.tolist(),minimum_observed_change=mn))
    return ret
def sharpness():
    hex_=np.array([[1.,0.],[.5,math.sqrt(3)/2],[-.5,math.sqrt(3)/2],[-1.,0.],[-.5,-math.sqrt(3)/2],[.5,-math.sqrt(3)/2]])
    four=np.array([[1.,0.],[1.,1.],[-1.,0.],[-1.,-1.]])
    ortho=np.array([[1.,2.],[-1.,2.],[1.,-2.],[-1.,-2.]])
    ret=[]
    for name,J,g,w in [('hexagon',hex_,hex_[1],1),('four_points',four,np.array([0.,1.]),1),('rectangle',ortho,ortho[1],1)]:
        H=J@J.T;cap=ETA*eps(J,0)/(4*T); obs=[]
        for k in range(1,11):
            t=10.**(-k);row=step(H,J@(t*g),0);assert row['w']==w and row['loss']<=cap+1e-14
            obs.append(dict(t=t,gap_to_supremum=cap-row['loss'],**row))
        assert cap-obs[-1]['loss']<2.1e-10
        ret.append(dict(name=name,rows=J.tolist(),direction=g.tolist(),exposure_gap_along_direction=margin(J@g,w),target_defect=eps(J,0),cap=cap,observations=obs))
    return ret
def threshold():
    k=3;P=np.eye(k)-np.ones((k,k))/k;H=P@np.diag([1.,1.,100.])@P
    lo,hi=.39,.41
    for _ in range(65):
        mid=(lo+hi)/2
        if phi(mid,3)<34/33:lo=mid
        else:hi=mid
    root=(hi+lo)/2;delta=1e-10
    def trial(B):
        u=np.array([-B,B/2+delta,B/2-delta]);res=step(H,u,0)
        slack=min(allrows(H,phi(B,3)))[0]
        sw=slope(u[1]);sy=slope(u[0]);bound=2*delta+ETA*(34*sy-33*sw)
        assert res['w']==1 and abs(res['change']-bound)<3e-14
        return dict(B=B,phi=phi(B,3),row_slack=slack,identity_change=float(bound),**res)
    samples=[trial(root+i*2e-6) for i in range(-500,501)]
    assert all(v['change']>0 for v in samples[:501]) and all(v['change']<0 for v in samples[501:])
    B=1.5;ph=phi(B,3);generic=1/(math.sqrt(2*(1+ph**2))-1)
    exact=134/(66*(ph-1)-2)
    modes=[]
    V=np.array([-1.,-1.,2.])/math.sqrt(6)
    for mu in [generic,exact*(1-1e-5),exact,exact*(1+1e-5)]:
        G=(P/(1+mu))+(67/(67+mu)-1/(1+mu))*np.outer(V,V)
        sl=min(allrows(G,ph))[0]
        modes.append(dict(mu=mu,minimum_cone_slack=sl))
    assert modes[1]['minimum_cone_slack']>0 and modes[-1]['minimum_cone_slack']<0
    return dict(H=H.tolist(),root=root,target=0,winner=1,challenger=2,delta=delta,spacing=2e-6,positive_count=sum(q['change']>0 for q in samples),negative_count=sum(q['change']<0 for q in samples),samples=samples,damping=dict(B=B,phi=ph,h=1,sufficient=generic,exact_upper=exact,tests=modes))
def plot(data):
    # All marks use stored observations, not regenerations from fitted curves.
    sharp=data['S2_sharpness'];th=data['S2_threshold'];F=ROOT/'figures';F.mkdir(exist_ok=True)
    s=[r'\documentclass[tikz,border=2pt]{standalone}',r'\usepackage{lmodern}',r'\definecolor{blue}{HTML}{245D70}\definecolor{brick}{HTML}{A14B2E}\definecolor{grayline}{HTML}{A9B2B4}',r'\begin{document}\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\small]']
    def write(x):s.append(x)
    for offset in (0,7.1):
        ticks=([.55+.93*j for j in range(4)] if offset==0 else [1.05,2.1,3.15])
        for gy in ticks: write(r'\draw[grayline!28] (%g,%g)--(%g,%g);'%(offset,gy,offset+5.4,gy))
        write(r'\draw[grayline] (%g,3.8)--(%g,.45)--(%g,.45);'%(offset,offset,offset+5.4))
    write(r'\node[anchor=west,font=\sffamily\bfseries] at (-.58,4.35){(a) Approach to the sharp bound};')
    write(r'\node[anchor=west,font=\sffamily\bfseries] at (6.51,4.35){(b) Sign reversal at the threshold};')
    for j in (0,1,2,3):
        e=-11+3*j;y=.55+(e+11)*.31
        write(r'\node[anchor=east,font=\scriptsize] at (-.03,%g){$10^{%d}$};'%(y,e))
    for k in (3,5,7,9):
        x=(k-2)*.65
        write(r'\node[below,font=\scriptsize] at (%g,.45){$10^{-%d}$};'%(x,k))
    for line,col,dash,mark in [(sharp[0],'blue','','*'),(sharp[1],'brick',',dashed','+')]:
        pts=[]
        for z in line['observations'][1:]:
            x=(-math.log10(z['t'])-2)*.65;y=.55+(math.log10(z['gap_to_supremum'])+11)*.31; pts.append('(%0.6f,%0.6f)'%(x,y))
        write(r'\draw[%s,thick%s] plot[mark=%s,mark size=1.3pt] coordinates {%s};'%(col,dash,mark,' '.join(pts)))
    write(r'\node[anchor=west,font=\scriptsize,blue] at (.03,3.8){$\bullet$ Hexagon};\node[anchor=west,font=\scriptsize,brick] at (2.1,3.8){$+$ Four points};')
    write(r'\node at (2.65,-.28){Scale $t$ (logarithmic)};\node[rotate=90,font=\scriptsize] at (-1.02,2.13){Bound minus observed loss};')
    pts=[]
    for z in th['samples'][::10]:
        x=7.1+(z['B']-th['root']+.001)*2600;y=2.1+z['change']*10500
        pts.append('(%0.6f,%0.6f)'%(x,y))
    write(r'\draw[grayline,dashed] (7.1,2.1)--(12.5,2.1);\draw[grayline,dotted] (9.7,.45)--(9.7,3.8);')
    write(r'\draw[blue,thick] plot coordinates {%s};'%' '.join(pts))
    for j in (-1,0,1):
        x=9.7+j*2.6
        write(r'\node[below,font=\scriptsize] at (%g,.45){$%d$};'%(x,j))
    for j in (-1,0,1):
        write(r'\node[left,font=\scriptsize] at (7.10,%g){$%d$};'%(2.1+j*1.05,j))
    write(r'\node at (9.8,-.28){$10^3(B/T-x_*)$};\node[rotate=90,font=\scriptsize] at (6.20,2.15){$10^4(m^+-m)$};')
    write(r'\end{tikzpicture}\end{document}')
    f=F/'sharpness_threshold.tex';f.write_text('\n'.join(s)+'\n');env=dict(os.environ,SOURCE_DATE_EPOCH='946684800')
    subprocess.run(['tectonic',f.name],cwd=F,env=env,check=True)
if __name__=='__main__':
    rng=np.random.Generator(np.random.PCG64(SEED))
    data=dict(parameters=dict(T=T,eta=ETA,seed=SEED,random_generator='NumPy PCG64',tie_rule='first index (zero-based)',arithmetic='IEEE binary64',steps='one hard-read parameter or score update; [m-m+]_+'),S1_symmetry=symmetry(rng),S1_exposure=exposure(),S1_slices=slice_test(rng),S2_sharpness=sharpness(),S2_threshold=threshold())
    out=ROOT/'results'/'s12.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    plot(json.loads(out.read_text()))
    print('S1-S2 experiments completed.')
