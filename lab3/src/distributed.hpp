#pragma once
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../parallel/decomposition.hpp"
#include "../../parallel/problem.hpp"
#ifdef _OPENMP
#include <omp.h>
#include <sched.h>
#endif

namespace distributed {
using Vector=std::vector<double>;
inline void check(int status,const char* operation) {
    if(status!=MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING];int length=0;
        MPI_Error_string(status,message,&length);
        throw std::runtime_error(std::string(operation)+": "+std::string(message,length));
    }
}
struct Grid {
    int M,N,rank,processes,px,py,cx,cy,sx,sy,nx,ny,left,right,down,up;
    double hx,hy;
    decomposition::Layout layout;
    decomposition::Block block;
    MPI_Comm comm;
    MPI_Datatype column;
    Grid(int m,int n,int force_px=0,int force_py=0)
        :M(m),N(n),hx(6.0/m),hy(5.0/n),comm(MPI_COMM_NULL),column(MPI_DATATYPE_NULL) {
        check(MPI_Comm_size(MPI_COMM_WORLD,&processes),"Comm_size");
        layout=decomposition::choose(M,N,processes,force_px,force_py);px=layout.px;py=layout.py;
        int dims[2]={px,py},periods[2]={0,0},coords[2];
        check(MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&comm),"Cart_create");
        check(MPI_Comm_rank(comm,&rank),"Comm_rank");
        check(MPI_Cart_coords(comm,rank,2,coords),"Cart_coords");cx=coords[0];cy=coords[1];
        block=layout.block(cx,cy);sx=block.sx;sy=block.sy;nx=block.nx;ny=block.ny;
        if(static_cast<long long>(nx)*ny>std::numeric_limits<int>::max())
            throw std::length_error("Local vector exceeds MPI count limit");
        check(MPI_Cart_shift(comm,0,1,&left,&right),"Cart_shift x");
        check(MPI_Cart_shift(comm,1,1,&down,&up),"Cart_shift y");
        check(MPI_Type_vector(nx,1,ny+2,MPI_DOUBLE,&column),"Type_vector");
        check(MPI_Type_commit(&column),"Type_commit");
    }
    ~Grid() {
        // Abort from main without entering collective cleanup during unwinding.
        if(std::uncaught_exception())return;
        if(column!=MPI_DATATYPE_NULL)MPI_Type_free(&column);
        if(comm!=MPI_COMM_NULL)MPI_Comm_free(&comm);
    }
    Grid(const Grid&)=delete;Grid& operator=(const Grid&)=delete;
    std::size_t index(int i,int j) const {return static_cast<std::size_t>(i)*(ny+2)+j;}
    std::size_t size() const {return static_cast<std::size_t>(nx+2)*(ny+2);}
    void sum(double* values,int n) const {
        check(MPI_Allreduce(MPI_IN_PLACE,values,n,MPI_DOUBLE,MPI_SUM,comm),"Allreduce sum");
    }
    double maximum(double value) const {
        check(MPI_Allreduce(MPI_IN_PLACE,&value,1,MPI_DOUBLE,MPI_MAX,comm),"Allreduce max");return value;
    }
    void exchange(Vector& v) const {
        check(MPI_Sendrecv(v.data()+index(1,1),ny,MPI_DOUBLE,left,10,
                          v.data()+index(nx+1,1),ny,MPI_DOUBLE,right,10,comm,MPI_STATUS_IGNORE),"exchange x+");
        check(MPI_Sendrecv(v.data()+index(nx,1),ny,MPI_DOUBLE,right,11,
                          v.data()+index(0,1),ny,MPI_DOUBLE,left,11,comm,MPI_STATUS_IGNORE),"exchange x-");
        check(MPI_Sendrecv(v.data()+index(1,1),1,column,down,12,
                          v.data()+index(1,ny+1),1,column,up,12,comm,MPI_STATUS_IGNORE),"exchange y+");
        check(MPI_Sendrecv(v.data()+index(1,ny),1,column,up,13,
                          v.data()+index(1,0),1,column,down,13,comm,MPI_STATUS_IGNORE),"exchange y-");
    }
};
inline double dot(const Grid& g,const Vector& a,const Vector& b) {
    double sum=0;
    #pragma omp parallel for collapse(2) reduction(+:sum) schedule(static)
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j) {
        const auto k=g.index(i,j);sum+=a[k]*b[k];
    }
    g.sum(&sum,1);return sum*g.hx*g.hy;
}
inline void apply(const Grid& g,Vector& v,const Vector& diag,Vector& out) {
    g.exchange(v);const double ax=1/(g.hx*g.hx),ay=1/(g.hy*g.hy);
    #pragma omp parallel for collapse(2) schedule(static)
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j) {
        const auto k=g.index(i,j);
        out[k]=diag[k]*v[k]-ax*(v[g.index(i-1,j)]+v[g.index(i+1,j)])-ay*(v[k-1]+v[k+1]);
    }
}
struct Assembly {
    std::vector<int> meta,counts,displacements;
    int total;
};
inline Assembly assembly(const Grid& g) {
    Assembly a;a.total=0;int own[4]={g.sx,g.sy,g.nx,g.ny};
    if(g.rank==0)a.meta.resize(4*g.processes);
    check(MPI_Gather(own,4,MPI_INT,a.meta.data(),4,MPI_INT,0,g.comm),"Gather metadata");
    if(g.rank==0) {
        a.counts.resize(g.processes);a.displacements.resize(g.processes);
        for(int p=0;p<g.processes;++p) {
            a.displacements[p]=a.total;a.counts[p]=a.meta[4*p+2]*a.meta[4*p+3];
            if(a.total>std::numeric_limits<int>::max()-a.counts[p])throw std::length_error("Global MPI count limit");
            a.total+=a.counts[p];
        }
    }
    return a;
}
inline Vector gather(const Grid& g,const Vector& x) {
    const Assembly a=assembly(g);Vector packed(static_cast<std::size_t>(g.nx)*g.ny);
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j)packed[(i-1)*g.ny+j-1]=x[g.index(i,j)];
    Vector received(g.rank==0?a.total:0);
    check(MPI_Gatherv(packed.data(),static_cast<int>(packed.size()),MPI_DOUBLE,received.data(),
                     a.counts.data(),a.displacements.data(),MPI_DOUBLE,0,g.comm),"Gatherv solution");
    Vector full;
    if(g.rank==0) {
        full.resize(static_cast<std::size_t>(g.M+1)*(g.N+1),0);
        for(int p=0;p<g.processes;++p) {
            const int* m=a.meta.data()+4*p;
            for(int i=0;i<m[2];++i)for(int j=0;j<m[3];++j)
                full[static_cast<std::size_t>(m[0]+i)*(g.N+1)+m[1]+j]=received[a.displacements[p]+i*m[3]+j];
        }
        for(int i=0;i<=g.M;++i)for(int j=0;j<=g.N;++j)
            if(i==0||j==0||i==g.M||j==g.N)full[static_cast<std::size_t>(i)*(g.N+1)+j]=std::sin(-3+i*g.hx+j*g.hy);
    }
    return full;
}
inline void save_solution(const Grid& g,const Vector& x,const std::string& name) {
    const Vector full=gather(g,x);
    if(g.rank==0) {
        std::ofstream out(name.c_str());if(!out)throw std::runtime_error("Cannot write "+name);
        out<<std::setprecision(17)<<"i,j,x,y,u,in_domain\n";
        for(int i=0;i<=g.M;++i)for(int j=0;j<=g.N;++j) {
            const double xx=-3+i*g.hx,yy=j*g.hy;
            out<<i<<','<<j<<','<<xx<<','<<yy<<','<<full[static_cast<std::size_t>(i)*(g.N+1)+j]
               <<','<<problem::inside(xx,yy)<<'\n';
        }
        if(!out)throw std::runtime_error("Write failed: "+name);
    }
}
inline Vector read_reference(const Grid& g,const std::string& name) {
    const Assembly a=assembly(g);Vector received(static_cast<std::size_t>(g.nx)*g.ny),packed;
    if(g.rank==0) {
        std::ifstream in(name.c_str());if(!in)throw std::runtime_error("Cannot read reference "+name);
        std::string line;std::getline(in,line);
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        if(line!="i,j,x,y,u,in_domain")throw std::runtime_error("Invalid reference header");
        Vector full(static_cast<std::size_t>(g.M+1)*(g.N+1));std::size_t count=0;
        while(std::getline(in,line)) {
            std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
            int i,j,inside;double xx,yy,u;
            if(!(row>>i>>j>>xx>>yy>>u>>inside)||i<0||i>g.M||j<0||j>g.N||
               static_cast<std::size_t>(i)*(g.N+1)+j!=count||count>=full.size()||
               std::abs(xx-(-3+i*g.hx))>1e-10||std::abs(yy-j*g.hy)>1e-10||!std::isfinite(u))
                throw std::runtime_error("Reference grid mismatch");
            full[count++]=u;
        }
        if(count!=full.size())throw std::runtime_error("Incomplete reference");
        packed.resize(a.total);
        for(int p=0;p<g.processes;++p) {
            const int* m=a.meta.data()+4*p;
            for(int i=0;i<m[2];++i)for(int j=0;j<m[3];++j)
                packed[a.displacements[p]+i*m[3]+j]=full[static_cast<std::size_t>(m[0]+i)*(g.N+1)+m[1]+j];
        }
    }
    check(MPI_Scatterv(packed.data(),a.counts.data(),a.displacements.data(),MPI_DOUBLE,
                       received.data(),static_cast<int>(received.size()),MPI_DOUBLE,0,g.comm),"Scatterv reference");
    Vector result(g.size(),0);
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j)result[g.index(i,j)]=received[(i-1)*g.ny+j-1];
    return result;
}
inline void save_layout(const Grid& g,const std::string& name) {
    int own[12]={g.cx,g.cy,g.block.x0,g.block.x1,g.block.y0,g.block.y1,
                 g.block.geometric_nx(),g.block.geometric_ny(),g.sx,g.sy,g.nx,g.ny};
    std::vector<int> all(g.rank==0?12*g.processes:0);
    check(MPI_Gather(own,12,MPI_INT,all.data(),12,MPI_INT,0,g.comm),"Gather layout");
    char host[MPI_MAX_PROCESSOR_NAME]={0};int length;
    check(MPI_Get_processor_name(host,&length),"processor_name");
    std::vector<char> hosts(g.rank==0?MPI_MAX_PROCESSOR_NAME*g.processes:0);
    check(MPI_Gather(host,MPI_MAX_PROCESSOR_NAME,MPI_CHAR,hosts.data(),MPI_MAX_PROCESSOR_NAME,MPI_CHAR,0,g.comm),"Gather hosts");
    if(g.rank==0) {
        std::ofstream out(name.c_str());if(!out)throw std::runtime_error("Cannot write layout");
        out<<"rank,host,cx,cy,x0,x1,y0,y1,geometric_nx,geometric_ny,sx,sy,nx,ny\n";
        for(int p=0;p<g.processes;++p) {
            out<<p<<','<<(hosts.data()+p*MPI_MAX_PROCESSOR_NAME);
            for(int j=0;j<12;++j)out<<','<<all[12*p+j];
            out<<'\n';
        }
    }
}
// Inspect the actual OpenMP team; MPI calls remain outside parallel regions.
inline void save_runtime(const Grid& g,const std::string& name) {
    int provided=0,is_main=0;check(MPI_Query_thread(&provided),"Query thread");
    check(MPI_Is_thread_main(&is_main),"Is thread main");
    if(!is_main||provided<MPI_THREAD_FUNNELED)throw std::runtime_error("MPI funneled contract failed");
    const int capacity=omp_get_max_threads();std::vector<int> own(6*capacity,-1);int actual=0;
    #pragma omp parallel
    {
        const int t=omp_get_thread_num(),cpu=sched_getcpu();
        #pragma omp single
        actual=omp_get_num_threads();
        cpu_set_t allowed;CPU_ZERO(&allowed);const int status=sched_getaffinity(0,sizeof(allowed),&allowed);
        int core=-1,socket=-1;
        std::ifstream core_in(("/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/topology/core_id").c_str());core_in>>core;
        std::ifstream socket_in(("/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/topology/physical_package_id").c_str());socket_in>>socket;
        own[6*t]=t;own[6*t+1]=cpu;own[6*t+2]=core;own[6*t+3]=socket;
        own[6*t+4]=status==0?CPU_COUNT(&allowed):-1;own[6*t+5]=provided;
    }
    int least=actual,most=actual;
    check(MPI_Allreduce(MPI_IN_PLACE,&least,1,MPI_INT,MPI_MIN,g.comm),"Team min");
    check(MPI_Allreduce(MPI_IN_PLACE,&most,1,MPI_INT,MPI_MAX,g.comm),"Team max");
    if(least!=most||actual!=capacity)throw std::runtime_error("Inconsistent or reduced OpenMP team");
    std::vector<int> all(g.rank==0?6*actual*g.processes:0);
    check(MPI_Gather(own.data(),6*actual,MPI_INT,all.data(),6*actual,MPI_INT,0,g.comm),"Gather runtime");
    char host[MPI_MAX_PROCESSOR_NAME]={0};int length;
    check(MPI_Get_processor_name(host,&length),"Runtime hostname");
    std::vector<char> hosts(g.rank==0?MPI_MAX_PROCESSOR_NAME*g.processes:0);
    check(MPI_Gather(host,MPI_MAX_PROCESSOR_NAME,MPI_CHAR,hosts.data(),MPI_MAX_PROCESSOR_NAME,MPI_CHAR,0,g.comm),"Runtime hosts");
    if(g.rank==0) {
        std::ofstream out(name.c_str());if(!out)throw std::runtime_error("Cannot write runtime");
        out<<"rank,host,thread,cpu,core,socket,affinity_cpus,mpi_thread_provided\n";
        for(int p=0;p<g.processes;++p)for(int t=0;t<actual;++t) {
            out<<p<<','<<(hosts.data()+p*MPI_MAX_PROCESSOR_NAME);
            for(int j=0;j<6;++j)out<<','<<all[6*(p*actual+t)+j];
            out<<'\n';
        }
        if(!out)throw std::runtime_error("Runtime write failed");
    }
}
inline void self_test(int M,int N) {
    Grid g(M,N);Vector v(g.size(),0),diag(g.size(),7),out(g.size(),0);
    auto field=[&](int i,int j){return i>0&&i<M&&j>0&&j<N?10000.0*i+j:0.0;};
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j)v[g.index(i,j)]=field(g.sx+i-1,g.sy+j-1);
    g.exchange(v);double bad=0;
    for(int j=1;j<=g.ny;++j) {
        bad=std::max(bad,std::abs(v[g.index(0,j)]-field(g.sx-1,g.sy+j-1)));
        bad=std::max(bad,std::abs(v[g.index(g.nx+1,j)]-field(g.sx+g.nx,g.sy+j-1)));
    }
    for(int i=1;i<=g.nx;++i) {
        bad=std::max(bad,std::abs(v[g.index(i,0)]-field(g.sx+i-1,g.sy-1)));
        bad=std::max(bad,std::abs(v[g.index(i,g.ny+1)]-field(g.sx+i-1,g.sy+g.ny)));
    }
    if(g.maximum(bad)!=0)throw std::runtime_error("Halo exchange self-test failed");
    apply(g,v,diag,out);const double ax=1/(g.hx*g.hx),ay=1/(g.hy*g.hy);bad=0;
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j) {
        const int I=g.sx+i-1,J=g.sy+j-1;
        const double expected=7*field(I,J)-ax*(field(I-1,J)+field(I+1,J))-ay*(field(I,J-1)+field(I,J+1));
        bad=std::max(bad,std::abs(out[g.index(i,j)]-expected)/(1+std::abs(expected)));
    }
    if(g.maximum(bad)>1e-13)throw std::runtime_error("Distributed stencil self-test failed");
    double expected_dot=0;
    for(int i=1;i<M;++i)for(int j=1;j<N;++j)expected_dot+=field(i,j)*field(i,j);
    expected_dot*=g.hx*g.hy;
    if(std::abs(dot(g,v,v)/expected_dot-1)>1e-12)throw std::runtime_error("Global dot self-test failed");
    const Vector full=gather(g,v);double gather_error=0;
    if(g.rank==0)for(int i=1;i<M;++i)for(int j=1;j<N;++j)
        gather_error=std::max(gather_error,std::abs(full[static_cast<std::size_t>(i)*(N+1)+j]-field(i,j)));
    if(g.maximum(gather_error)!=0)throw std::runtime_error("Gatherv self-test failed");
    if(g.rank==0)std::cout<<"PASS: halos, distributed stencil, global dot, Gatherv; grid="<<M<<'x'<<N
                       <<", ranks="<<g.processes<<", threads="<<omp_get_max_threads()<<", layout="<<g.px<<'x'<<g.py<<'\n';
}
}
