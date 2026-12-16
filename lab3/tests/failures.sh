#!/bin/bash
# Expected failures verify that a rank-local error terminates the whole MPI job.
set -euo pipefail
export LC_ALL=C OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
module load OpenMPI/4.0.0
mkdir -p results/negative
check_failure() {
    local name=$1 expected=$2
    shift 2
    local status=0
    timeout 45 mpirun --bind-to core --map-by ppr:4:node --cpus-per-proc 4 -np 4 ./hybrid "$@" \
        > "results/negative/${name}.out" 2> "results/negative/${name}.err" || status=$?
    if [ "$status" -eq 0 ] || [ "$status" -eq 124 ]; then
        echo "FAIL: ${name}: expected rejection without a timeout, received ${status}"
        exit 1
    fi
    if ! grep -Fq "$expected" "results/negative/${name}.err"; then
        echo "FAIL: ${name}: missing expected diagnostic"
        cat "results/negative/${name}.err"
        exit 1
    fi
    echo "PASS: ${name}: expected rejection, exit ${status}, no hang"
}
{
    check_failure bad_tolerance 'Require M,N >= 3 and finite delta > 0' 80 80 nan
    check_failure bad_layout 'violates geometric aspect or balance bounds' 80 80 1e-9 - - 0 --px 1 --py 4
    check_failure missing_reference 'Cannot read reference' 80 80 1e-9 - - 0 --reference results/negative/no_reference.csv
    check_failure wrong_reference_grid 'Reference grid mismatch' 80 80 1e-9 - - 0 --reference results/solution_serial_20.csv
    missing="results/negative/nonexistent_${LSB_JOBID:-$$}"
    check_failure unwritable_output 'Cannot write' 80 80 1e-9 "${missing}/output.csv" -
    echo 'NEGATIVE_TESTS_COMPLETE'
} | tee results/negative_tests.log
