MPICXX = mpicxx
CXX = g++
CXXFLAGS = -O1 -std=c++11 -Wall -Wextra -Wno-unknown-pragmas -DOMPI_SKIP_MPICXX=1

all: mpi serial tests/decomposition

mpi: src/solver.cpp src/distributed.hpp ../parallel/problem.hpp ../parallel/decomposition.hpp Makefile
	$(MPICXX) $(CXXFLAGS) $< -o $@

serial: ../lab1/src/solver.cpp Makefile
	$(CXX) $(CXXFLAGS) $< -o $@

tests/decomposition: tests/decomposition.cpp ../parallel/problem.hpp ../parallel/decomposition.hpp Makefile
	$(CXX) $(CXXFLAGS) $< -o $@

test: all
	./tests/decomposition
	mpirun --bind-to core -np 1 ./mpi --self-test
	mpirun --bind-to core -np 2 ./mpi --self-test
	mpirun --bind-to core -np 4 ./mpi --self-test

clean:
	rm -f mpi serial tests/decomposition

.PHONY: all test clean
