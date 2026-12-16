from __future__ import print_function
import csv,json,os,sys,re
root=sys.argv[1] if len(sys.argv)>1 else 'results'
def read(name):
    with open(os.path.join(root,name)) as f:return list(csv.DictReader(f))
def compare(a,b):
    x,y=read(a),read(b);assert len(x)==len(y),(a,b)
    assert all((p['i'],p['j'])==(q['i'],q['j']) for p,q in zip(x,y))
    error=max(abs(float(p['u'])-float(q['u'])) for p,q in zip(x,y));assert error<1e-10,(b,error);return error
checks={};differences={}
for p in [1,2,4]:
    for t in [1,2,4,8]:
        tag='p{0}_t{1}'.format(p,t)
        differences[tag]=compare('solution_serial_80.csv','solution_80_'+tag+'.csv')
for p in [3,6]:
    differences['uneven_p{0}_t2'.format(p)]=compare('solution_serial_97_65.csv','solution_97_65_p{0}_t2.csv'.format(p))
differences['forced_2x1']=compare('solution_serial_80.csv','solution_forced.csv')
for name in os.listdir(root):
    if not name.startswith('runtime_') or not name.endswith('.csv'):continue
    rows=read(name);match=re.search(r'p(\d+)_t(\d+)',name)
    assert match,name
    expected_p,expected_t=map(int,match.groups());assert len(rows)==expected_p*expected_t,name
    ranks=set(int(r['rank']) for r in rows)
    assert ranks==set(range(len(ranks))),name
    teams=[set(int(r['thread']) for r in rows if int(r['rank'])==p) for p in ranks]
    assert all(team==set(range(len(team))) and team==teams[0] for team in teams),name
    physical=[(r['host'],r['socket'],r['core']) for r in rows]
    assert len(set(physical))==len(rows),(name,'overlapping physical cores')
    assert all(int(r['cpu'])>=0 and int(r['core'])>=0 and int(r['socket'])>=0 and int(r['mpi_thread_provided'])>=1 and int(r['affinity_cpus'])>=1 for r in rows),name
    if 'p4_t8_large' in name:assert len(set(r['host'] for r in rows))==2,name
trace=read('trace_hybrid_80.csv');assert [int(r['iteration']) for r in trace]==list(range(len(trace)))
assert float(trace[-1]['step_norm'])<1e-9 and float(trace[-1]['relative_residual'])<1e-8
increase=max(float(b['functional'])-float(a['functional']) for a,b in zip(trace,trace[1:]));assert increase<1e-7
exact=[r for r in read('checks_hybrid.csv') if r['manufactured']=='1'];assert len(exact)==3
errors=[float(r['sine_error_l2']) for r in exact];ratios=[errors[i-1]/errors[i] for i in [1,2]]
assert all(3.5<x<4.5 for x in ratios)
for r in read('checks_hybrid.csv')+read('checks_serial.csv'):
    assert r['converged']=='1' and float(r['relative_residual'])<1e-8,r
    if r['mode']=='hybrid':assert int(r['threads'])>=1
checks.update(passed=True,solution_max_differences=differences,maximum_solution_difference=max(differences.values()),
              functional_max_increase=increase,manufactured_l2_errors=errors,manufactured_error_ratios=ratios,
              final_iteration_error_l2_80=float(trace[-1]['iter_error_l2']),final_iteration_error_max_80=float(trace[-1]['iter_error_max']),
              runtime_files_checked=sum(n.startswith('runtime_') and n.endswith('.csv') for n in os.listdir(root)))
with open(os.path.join(root,'validation.json'),'w') as f:json.dump(checks,f,indent=2);f.write('\n')
print('PASS: hybrid/serial agreement, thread counts, unique physical-core binding, funneled MPI, uneven grids, full history, manufactured convergence')
print(json.dumps(checks,indent=2))
