"""Validate fresh MPI+OpenMP measurements and build report tables and figures."""
import argparse
import csv
import gzip
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np

B=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--results',type=Path,default=B/'results')
args=parser.parse_args();R=args.results;P=B/'plots';T=B/'report_latex/tables';I=B/'report_latex/images'
for path in [P,T,I]:path.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'figure.dpi':130,'savefig.dpi':180,
                     'axes.spines.top':False,'axes.spines.right':False})
def rows(name):
    with (R/name).open() as f:return list(csv.DictReader(f))
def load(name,m,n):
    path=R/name
    if path.exists():data=np.genfromtxt(path,delimiter=',',names=True)
    else:
        with gzip.open(str(path)+'.gz','rt') as f:data=np.genfromtxt(f,delimiter=',',names=True)
    return {k:data[k].reshape(m+1,n+1) for k in data.dtype.names}
def save(fig,name):
    fig.savefig(P/name);(I/name).write_bytes((P/name).read_bytes());plt.close(fig)
def fmt(value,digits=6):
    s=f'{float(value):.{digits}g}'
    if 'e' in s:
        a,e=s.split('e');s=a.replace('.','{,}')+r'\cdot10^{'+str(int(e))+'}'
    else:s=s.replace('.','{,}')
    return '$'+s+'$'
def table(name,caption,headers,data,columns):
    s='\\begin{table}[H]\n\\centering\\small\n\\caption{'+caption+'}\n\\begin{tabular}{'+columns+'}\n\\toprule\n'
    s+=' & '.join(headers)+r' \\'+'\n\\midrule\n'
    s+='\n'.join(' & '.join(map(str,row))+r' \\' for row in data)
    (T/(name+'.tex')).write_text(s+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
def boundary(ax):
    x=np.linspace(-3,3,1601);q=np.sqrt(np.maximum(0,9-x*x))
    ax.plot(x,2+q,c='#172b4d',lw=.7);ax.plot(x,np.abs(q-2),c='#172b4d',lw=.7)
    ax.set(xlabel='x',ylabel='y',aspect='equal',xlim=(-3.1,3.1),ylim=(-.1,5.1))

validation=json.loads((R/'validation.json').read_text());assert validation['passed']
assert (R/'negative_tests.log').read_text().count('PASS:')==5
groups=[]
for name in ['serial_raw.csv','hybrid_raw.csv','mpi_raw.csv']:
    bucket={}
    for r in rows(name):
        assert r['converged']=='1' and float(r['relative_residual'])<1e-8 and float(r['step_norm'])<1e-9,r
        assert np.isfinite(float(r['seconds'])) and float(r['seconds'])>0
        key=(r['mode'],int(r['M']),int(r['N']),int(r.get('processes','1')),int(r['threads']))
        bucket.setdefault(key,[]).append(r)
    for (mode,m,n,p,t),data in bucket.items():
        times=[float(r['seconds']) for r in data];iters=[int(r['iterations']) for r in data]
        expected=5 if m<=80 else 3;assert len(data)==expected,(mode,m,n,p,t,len(data))
        groups.append(dict(mode=mode,M=m,N=n,processes=p,threads=t,cores=p*t,repeats=len(data),
                           median_seconds=statistics.median(times),min_seconds=min(times),max_seconds=max(times),
                           iterations=int(statistics.median(iters)),min_iterations=min(iters),max_iterations=max(iters),
                           max_restarts=max(int(r['restarts']) for r in data),
                           relative_residual=max(float(r['relative_residual']) for r in data)))
for g in groups:
    base=next(r for r in groups if r['mode']=='serial' and r['M']==g['M'] and r['N']==g['N'])
    g['speedup']=base['median_seconds']/g['median_seconds'];g['efficiency']=g['speedup']/g['cores']
assert len(groups)==23 and sum(g['repeats'] for g in groups)==79
expected={(80,80,p,4) for p in [1,2]}|{(m,n,p,t) for m,n,p in [(400,600,2),(800,1200,4)] for t in [1,2,4,8]}
assert {(g['M'],g['N'],g['processes'],g['threads']) for g in groups if g['mode']=='hybrid'}==expected
with (R/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(groups[0]));writer.writeheader();writer.writerows(groups)
base=[g for g in groups if g['mode']=='serial']
table('serial','Последовательная база той же серии, ключ -O1.',[r'$M\times N$','Итераций','Время, с'],
      [[f"${g['M']}\\times{g['N']}$",g['iterations'],fmt(g['median_seconds'])] for g in base],'rrr')
for which in ['main','large']:
    data=[g for g in groups if g['mode']=='hybrid' and ((g['M']==80)==(which=='main'))]
    table('hybrid_'+which,'Основная сетка: MPI + OpenMP.' if which=='main' else 'Таблица 3 приложения: MPI + OpenMP.',
          [r'$P$',r'$T$',r'$M\times N$','Итераций','Время, с',r'$S$'],
          [[g['processes'],g['threads'],f"${g['M']}\\times{g['N']}$",g['iterations'],fmt(g['median_seconds']),fmt(g['speedup'],4)] for g in data],'rrrrrr')
comparison=[]
for h in [g for g in groups if g['mode']=='hybrid' and g['M']>80]:
    m=next(g for g in groups if g['mode']=='mpi' and g['M']==h['M'] and g['cores']==h['cores'])
    comparison.append(dict(M=h['M'],N=h['N'],cores=h['cores'],processes=h['processes'],threads=h['threads'],
                           hybrid_seconds=h['median_seconds'],mpi_seconds=m['median_seconds'],ratio=m['median_seconds']/h['median_seconds']))
table('comparison','Сравнение с чистым MPI на том же числе физических ядер.',
      [r'$M\times N$',r'$P\times T$','MPI, с','Гибрид, с',r'$t_{MPI}/t_{hyb}$'],
      [[f"${g['M']}\\times{g['N']}$",f"${g['processes']}\\times{g['threads']}$",fmt(g['mpi_seconds']),fmt(g['hybrid_seconds']),fmt(g['ratio'],4)] for g in comparison],'rrrrr')
exact=[r for r in rows('checks_hybrid.csv') if r['manufactured']=='1']
table('exact','Проверочная задача с точным решением, $P=2$, $T=4$.',
      [r'$M\times N$',r'$\|w-u_{\rm exact}\|_E$',r'$\|w-u_{\rm exact}\|_\infty$','Отношение норм'],
      [[f"${r['M']}\\times{r['N']}$",fmt(r['sine_error_l2']),fmt(r['sine_error_max']),
        '---' if i==0 else fmt(float(exact[i-1]['sine_error_l2'])/float(r['sine_error_l2']),4)] for i,r in enumerate(exact)],'rrrr')
table('validation','Максимальные отличия от последовательной версии на $80\times80$.',
      [r'$P$',r'$T$','Отличие'],
      [[p,t,fmt(validation['solution_max_differences'][f'p{p}_t{t}'],3)] for p in [1,2,4] for t in [1,2,4,8]],'rrr')
fig,axes=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
for ax,m in zip(axes,[400,800]):
    for mode,label in [('hybrid','MPI + OpenMP'),('mpi','Чистый MPI')]:
        data=sorted([g for g in groups if g['mode']==mode and g['M']==m],key=lambda g:g['cores'])
        ax.plot([g['cores'] for g in data],[g['speedup'] for g in data],'o-',label=label)
    ax.set(xlabel='Физические ядра P × T',ylabel='Ускорение',ylim=(0,None),title=f'{m} × {600 if m==400 else 1200}')
    ax.plot([data[0]['cores'],data[-1]['cores']],[data[0]['cores'],data[-1]['cores']],'--',c='#94a3b8',label='Идеально: S = P × T')
    ax.grid(alpha=.2);ax.legend(fontsize=10)
fig.suptitle('Ускорение относительно последовательной версии, -O1');save(fig,'speedup.png')
fig,axes=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
for ax,m in zip(axes,[400,800]):
    for mode,label in [('hybrid','MPI + OpenMP'),('mpi','Чистый MPI')]:
        data=sorted([g for g in groups if g['mode']==mode and g['M']==m],key=lambda g:g['cores'])
        med=np.array([g['median_seconds'] for g in data]);low=np.array([g['min_seconds'] for g in data]);high=np.array([g['max_seconds'] for g in data])
        ax.errorbar([g['cores'] for g in data],med,yerr=[med-low,high-med],fmt='o-',capsize=4,label=label)
    ax.set(xlabel='Физические ядра P × T',ylabel='Время, с',title=f'{m} × {600 if m==400 else 1200}')
    ax.grid(alpha=.2);ax.legend(fontsize=10)
fig.suptitle('Медиана и диапазон трёх измерений');save(fig,'comparison.png')
trace=np.genfromtxt(R/'trace_hybrid_80.csv',delimiter=',',names=True)
fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
for ax,key,title,ylabel in zip(axes,['step_norm','relative_residual','iter_error_max'],
    ['Изменение решения','Истинная невязка','Итерационная ошибка'],['‖Δw‖E','‖B − Aw‖E / ‖B‖E','max |wᵏ − wref|']):
    data=trace[1:] if key=='step_norm' else trace
    ax.semilogy(data['iteration'],data[key]);ax.set(title=title,xlabel='Итерация',ylabel=ylabel);ax.grid(alpha=.2)
axes[0].axhline(1e-9,c='#9a3412',ls='--');save(fig,'convergence.png')
fig,ax=plt.subplots(figsize=(7,3.7),layout='constrained')
for n in [20,40,80]:
    d=np.genfromtxt(R/f'trace_exact_{n}.csv',delimiter=',',names=True)
    ax.semilogy(d['iteration'],d['exact_error_max'],label=f'{n} × {n}')
ax.set(xlabel='Итерация',ylabel='max |wᵏ − sin(x+y)|',title='MPI + OpenMP: ошибка проверочной задачи');ax.grid(alpha=.2);ax.legend();save(fig,'exact_error.png')
ref=load('reference_80.csv',80,80);mask=ref['in_domain']==0;final_iteration=int(trace['iteration'][-1])
chosen=[0,50,150,final_iteration];frames=[]
for it in chosen:
    d=load(f'snapshots/snapshot_{it:05d}.csv',80,80);frames.append((it,d,np.abs(d['u']-ref['u'])))
fig,axes=plt.subplots(2,2,figsize=(10.4,8.2),layout='constrained')
for ax,(it,d,error) in zip(axes.ravel(),frames):
    im=ax.pcolormesh(d['x'],d['y'],np.ma.array(np.maximum(error,1e-12),mask=mask),
                     norm=LogNorm(1e-10,2),cmap='magma',shading='auto');boundary(ax);ax.set_title(f'Итерация {it}')
fig.colorbar(im,ax=axes.ravel().tolist(),label='|wᵏ − wref|, единая шкала');save(fig,'spatial_error.png')
# A fixed neighbourhood of the largest error on iteration 50.
error=frames[1][2];where=np.unravel_index(np.argmax(np.where(mask,-1,error)),error.shape)
xc,yc=ref['x'][where],ref['y'][where];extent=(max(-3,xc-.65),min(3,xc+.65),max(0,yc-.65),min(5,yc+.65))
fig,axes=plt.subplots(2,2,figsize=(10.4,8.2),layout='constrained')
for ax,(it,d,error) in zip(axes.ravel(),frames):
    im=ax.pcolormesh(d['x'],d['y'],np.ma.array(np.maximum(error,1e-12),mask=mask),
                     norm=LogNorm(1e-10,2),cmap='magma',shading='auto')
    boundary(ax);ax.set(xlim=extent[:2],ylim=extent[2:],title=f'Итерация {it}')
fig.colorbar(im,ax=axes.ravel().tolist(),label='|wᵏ − wref|, единая шкала');save(fig,'local_error.png')
fig,axes=plt.subplots(1,3,figsize=(10.5,3.8),layout='constrained')
for ax,p in zip(axes,[1,2,4]):
    layout=rows(f'layout_p{p}_t4.csv')
    for r in layout:
        x0=-3+int(r['x0'])*6/80;y0=int(r['y0'])*5/80
        width=(int(r['x1'])-int(r['x0']))*6/80;height=(int(r['y1'])-int(r['y0']))*5/80
        ax.add_patch(Rectangle((x0,y0),width,height,facecolor=plt.cm.Set3(int(r['rank'])/max(p,1)),edgecolor='#1e293b',lw=1))
        ax.text(x0+width/2,y0+height/2,f"ранг {r['rank']}\n{r['nx']}×{r['ny']}",ha='center',va='center',fontsize=12)
    ax.set(xlim=(-3,3),ylim=(0,5),aspect='equal',xlabel='x',ylabel='y',title=f'P = {p}, T = 4')
save(fig,'decomposition.png')
d=load('solution_800_1200.csv',800,1200)
fig,ax=plt.subplots(figsize=(6.8,5.3),layout='constrained')
im=ax.pcolormesh(d['x'],d['y'],np.ma.array(d['u'],mask=d['in_domain']==0),shading='auto',cmap='viridis')
boundary(ax);ax.set_title('MPI + OpenMP: решение, 800 × 1200');fig.colorbar(im,ax=ax,label='u(x,y)',shrink=.85);save(fig,'solution.png')
best=max((g for g in groups if g['mode']=='hybrid'),key=lambda g:g['speedup'])
(T/'conclusion.tex').write_text('Наибольшее измеренное ускорение гибридной программы составило '+fmt(best['speedup'],4)+' при $P='+str(best['processes'])+'$, $T='+str(best['threads'])+'$ на сетке $'+str(best['M'])+'\\times'+str(best['N'])+'$.\n')
with (R/'analysis.json').open('w') as f:json.dump({'configurations':len(groups),'timings':79,'max_efficiency':max(g['efficiency'] for g in groups if g['mode']=='hybrid'),'best':best,'comparisons':comparison,'max_restarts':max(g['max_restarts'] for g in groups),'iteration_ranges':[[g['mode'],g['M'],g['processes'],g['threads'],g['min_iterations'],g['max_iterations']] for g in groups],'local_error_extent':extent,'local_error_center':[float(xc),float(yc)]},f,indent=2)
print(json.dumps({'configurations':len(groups),'timings':79,'best':best},indent=2))
