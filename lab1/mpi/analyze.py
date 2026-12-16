"""Validate fresh MPI measurements and build report tables and figures."""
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
assert 'PASS:' in (R/'tests.log').read_text()
groups=[]
for name in ['serial_raw.csv','parallel_raw.csv']:
    bucket={}
    for r in rows(name):
        assert r['converged']=='1' and r['restarts']=='0',r
        key=(r['mode'],int(r['M']),int(r['N']),int(r.get('processes','1')),int(r['threads']))
        bucket.setdefault(key,[]).append(r)
    for (mode,m,n,p,t),data in bucket.items():
        assert len({r['iterations'] for r in data})==1
        times=[float(r['seconds']) for r in data]
        expected=5 if m<=80 else 3;assert len(data)==expected,(mode,m,n,p,len(data))
        groups.append(dict(mode=mode,M=m,N=n,processes=p,threads=t,repeats=len(data),
                           median_seconds=statistics.median(times),min_seconds=min(times),max_seconds=max(times),
                           iterations=int(data[0]['iterations']),px=int(data[0].get('px',1)),py=int(data[0].get('py',1)),
                           relative_residual=max(float(r['relative_residual']) for r in data)))
for g in groups:
    base=next(r for r in groups if r['mode']=='serial' and r['M']==g['M'] and r['N']==g['N'])
    g['speedup']=base['median_seconds']/g['median_seconds'];g['efficiency']=g['speedup']/(g['processes']*g['threads'])
assert len(groups)==16 and sum(g['repeats'] for g in groups)==60
with (R/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(groups[0]));writer.writeheader();writer.writerows(groups)
base=[g for g in groups if g['mode']=='serial']
table('serial','Последовательная база, измеренная в том же задании с ключом -O1.',
      [r'$M\times N$','Итераций','Время, с'],
      [[f"${g['M']}\\times{g['N']}$",g['iterations'],fmt(g['median_seconds'])] for g in base],'rrr')
for which in ['main','large']:
    data=[g for g in groups if g['mode']=='mpi' and ((g['M']==80)==(which=='main'))]
    table('mpi_'+which,'MPI на основной сетке.' if which=='main' else 'Результаты таблицы 2 приложения: MPI.',
          ['Процессы',r'$M\times N$',r'$P_x\times P_y$','Итераций','Время, с',r'$S$'],
          [[g['processes'],f"${g['M']}\\times{g['N']}$",f"${g['px']}\\times{g['py']}$",g['iterations'],fmt(g['median_seconds']),fmt(g['speedup'],4)] for g in data],'rrrrrr')
exact=[r for r in rows('checks_parallel.csv') if r['manufactured']=='1']
table('exact','Проверочная задача с точным решением, четыре MPI-процесса.',
      [r'$M\times N$',r'$\|w-u_{\rm exact}\|_E$',r'$\|w-u_{\rm exact}\|_\infty$','Отношение норм'],
      [[f"${r['M']}\\times{r['N']}$",fmt(r['sine_error_l2']),fmt(r['sine_error_max']),
        '---' if i==0 else fmt(float(exact[i-1]['sine_error_l2'])/float(r['sine_error_l2']),4)] for i,r in enumerate(exact)],'rrrr')
table('validation','Максимальные отличия от последовательной версии.',
      ['Проверка','Отличие'],
      [['$80\\times80$, MPI '+str(p),fmt(validation[f'mpi_80_p{p}_max_difference'],3)] for p in [1,2,4]]+
      [['$80\\times80$, принудительно $2\\times1$',fmt(validation['forced_2x1_max_difference'],3)]]+
      [['$97\\times65$, MPI '+str(p),fmt(validation[f'uneven_97x65_p{p}_max_difference'],3)] for p in [3,6]],'lr')
fig,axes=plt.subplots(1,2,figsize=(10.5,3.9),layout='constrained')
for ax,small in zip(axes,[True,False]):
    for m,n in [(80,80),(400,600),(800,1200)]:
        data=sorted([g for g in groups if g['mode']=='mpi' and g['M']==m and (m==80)==small],key=lambda g:g['processes'])
        if data:ax.plot([g['processes'] for g in data],[g['speedup'] for g in data],'o-',label=f'{m} × {n}')
    ax.axhline(1,c='#94a3b8',ls='--',lw=1);ax.set(xlabel='Число MPI-процессов',ylabel='Ускорение',ylim=(0,None),
        title='Основная сетка' if small else 'Большие сетки');ax.grid(alpha=.2);ax.legend(fontsize=11)
fig.suptitle('MPI: C++, -O1; последовательная база той же серии');save(fig,'speedup.png')
trace=np.genfromtxt(R/'trace_mpi_80.csv',delimiter=',',names=True)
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
ax.set(xlabel='Итерация',ylabel='max |wᵏ − sin(x+y)|',title='MPI: ошибка проверочной задачи');ax.grid(alpha=.2);ax.legend();save(fig,'exact_error.png')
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
    layout=rows(f'layout_80_p{p}.csv')
    for r in layout:
        x0=-3+int(r['x0'])*6/80;y0=int(r['y0'])*5/80
        width=(int(r['x1'])-int(r['x0']))*6/80;height=(int(r['y1'])-int(r['y0']))*5/80
        ax.add_patch(Rectangle((x0,y0),width,height,facecolor=plt.cm.Set3(int(r['rank'])/max(p,1)),edgecolor='#1e293b',lw=1))
        ax.text(x0+width/2,y0+height/2,f"ранг {r['rank']}\n{r['nx']}×{r['ny']}",ha='center',va='center',fontsize=12)
    ax.set(xlim=(-3,3),ylim=(0,5),aspect='equal',xlabel='x',ylabel='y',title=f'{p} MPI-процесс'+('а' if p>1 else ''))
save(fig,'decomposition.png')
d=load('solution_800_1200.csv',800,1200)
fig,ax=plt.subplots(figsize=(6.8,5.3),layout='constrained')
im=ax.pcolormesh(d['x'],d['y'],np.ma.array(d['u'],mask=d['in_domain']==0),shading='auto',cmap='viridis')
boundary(ax);ax.set_title('MPI: решение, 800 × 1200');fig.colorbar(im,ax=ax,label='u(x,y)',shrink=.85);save(fig,'solution.png')
best=max((g for g in groups if g['mode']=='mpi'),key=lambda g:g['speedup'])
(T/'conclusion.tex').write_text('Наибольшее измеренное ускорение MPI составило '+fmt(best['speedup'],4)+' при '+str(best['processes'])+' процессах на сетке $'+str(best['M'])+'\\times'+str(best['N'])+'$.\n')
with (R/'analysis.json').open('w') as f:json.dump({'configurations':len(groups),'timings':60,'best':best,'local_error_extent':extent,'local_error_center':[float(xc),float(yc)]},f,indent=2)
print(json.dumps({'configurations':len(groups),'timings':60,'best':best},indent=2))
