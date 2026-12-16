MPICXX = mpicxx
CXX = g++
CXXFLAGS = -O1 -std=c++11 -Wall -Wextra -DOMPI_SKIP_MPICXX=1

all: hybrid mpi serial tests/decomposition

hybrid: src/solver.cpp src/distributed.hpp ../parallel/problem.hpp ../parallel/decomposition.hpp Makefile
	$(MPICXX) $(CXXFLAGS) -fopenmp $< -o $@

mpi: ../lab2/src/solver.cpp ../lab2/src/distributed.hpp ../parallel/problem.hpp ../parallel/decomposition.hpp Makefile
	$(MPICXX) $(CXXFLAGS) -Wno-unknown-pragmas $< -o $@

serial: ../lab1/src/solver.cpp Makefile
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas $< -o $@

tests/decomposition: tests/decomposition.cpp ../parallel/problem.hpp ../parallel/decomposition.hpp Makefile
	$(CXX) $(CXXFLAGS) $< -o $@

test: all
	./tests/decomposition
	OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close mpirun --bind-to core --map-by slot:PE=4 -np 1 ./hybrid --self-test
	OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close mpirun --bind-to core --map-by slot:PE=4 -np 2 ./hybrid --self-test

clean:
	rm -f hybrid mpi serial tests/decomposition

.PHONY: all test clean
