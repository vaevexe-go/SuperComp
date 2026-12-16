from __future__ import print_function
import csv,json,math,os,sys
root=sys.argv[1] if len(sys.argv)>1 else 'results'
def read(name):
    with open(os.path.join(root,name)) as f:return list(csv.DictReader(f))
def solution(name):
    rows=read(name);return [(int(r['i']),int(r['j']),float(r['u'])) for r in rows]
def compare(a,b):
    x,y=solution(a),solution(b)
    assert len(x)==len(y),(a,b,len(x),len(y))
    assert all(p[:2]==q[:2] for p,q in zip(x,y))
    error=max(abs(p[2]-q[2]) for p,q in zip(x,y));assert error<1e-10,(a,b,error);return error
checks={}
for p in [1,2,4]:checks['mpi_80_p{0}_max_difference'.format(p)]=compare('solution_serial_80.csv','solution_mpi_80_p{0}.csv'.format(p))
checks['forced_2x1_max_difference']=compare('solution_serial_80.csv','solution_mpi_80_2x1.csv')
for p in [3,6]:checks['uneven_97x65_p{0}_max_difference'.format(p)]=compare('solution_serial_97_65.csv','solution_mpi_97_65_p{0}.csv'.format(p))
for p in [1,2,4,32]:
    rows=read('layout_80_p{0}.csv'.format(p));assert len(rows)==p
    assert sum(int(r['nx'])*int(r['ny']) for r in rows)==79*79
    assert all(.5<=float(r['geometric_nx'])/float(r['geometric_ny'])<=2 for r in rows)
    assert max(int(r['nx']) for r in rows)-min(int(r['nx']) for r in rows)<=1
    assert max(int(r['ny']) for r in rows)-min(int(r['ny']) for r in rows)<=1
trace=read('trace_mpi_80.csv');assert [int(r['iteration']) for r in trace]==list(range(len(trace)))
assert float(trace[-1]['step_norm'])<1e-9 and float(trace[-1]['relative_residual'])<1e-8
checks['final_iteration_error_l2_80']=float(trace[-1]['iter_error_l2'])
checks['final_iteration_error_max_80']=float(trace[-1]['iter_error_max'])
checks['functional_max_increase']=max(float(b['functional'])-float(a['functional']) for a,b in zip(trace,trace[1:]));assert checks['functional_max_increase']<1e-7
exact=[r for r in read('checks_parallel.csv') if r['manufactured']=='1'];assert len(exact)==3
errors=[float(r['sine_error_l2']) for r in exact]
ratios=[errors[i-1]/errors[i] for i in [1,2]];assert all(3.5<x<4.5 for x in ratios)
checks['manufactured_l2_errors']=errors;checks['manufactured_error_ratios']=ratios
for row in read('checks_parallel.csv')+read('checks_serial.csv'):
    assert row['converged']=='1';assert float(row['relative_residual'])<1e-8
checks['passed']=True
with open(os.path.join(root,'validation.json'),'w') as f:json.dump(checks,f,indent=2);f.write('\n')
print('PASS: serial/MPI agreement, forced orientation, uneven grids, layouts, full iteration history, manufactured convergence')
print(json.dumps(checks,indent=2))
