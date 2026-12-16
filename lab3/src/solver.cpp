#include "distributed.hpp"
using distributed::Grid;
using distributed::Vector;
using distributed::dot;
using distributed::apply;
using distributed::save_solution;
using distributed::read_reference;
using distributed::check;

static int positive_int(const std::string& s) {
    std::size_t end=0;const long value=std::stol(s,&end);
    if(end!=s.size()||value<1||value>std::numeric_limits<int>::max()-1)
        throw std::invalid_argument("Invalid positive integer: "+s);
    return static_cast<int>(value);
}
static void write_history(std::ostream& out,const Grid& g,int iteration,double step,double functional,
                          Vector& x,const Vector& b,const Vector& diag,Vector& ax,
                          const Vector& reference,bool manufactured,double bnorm) {
    apply(g,x,diag,ax);
    double s0=0,s1=0,s2=0,m0=0,m1=0;
    #pragma omp parallel for collapse(2) reduction(+:s0,s1,s2) reduction(max:m0,m1) schedule(static)
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j) {
        const auto k=g.index(i,j);const double rr=b[k]-ax[k];s0+=rr*rr;
        if(!reference.empty()) {
            const double e=x[k]-reference[k];s1+=e*e;m0=std::max(m0,std::abs(e));
        }
        if(manufactured) {
            const double e=x[k]-std::sin(-3+(g.sx+i-1)*g.hx+(g.sy+j-1)*g.hy);
            s2+=e*e;m1=std::max(m1,std::abs(e));
        }
    }
    double sums[3]={s0,s1,s2},maxima[2]={m0,m1};
    g.sum(sums,3);
    check(MPI_Allreduce(MPI_IN_PLACE,maxima,2,MPI_DOUBLE,MPI_MAX,g.comm),"History maxima");
    if(g.rank==0) {
        const double nan=std::numeric_limits<double>::quiet_NaN(),residual=std::sqrt(sums[0]*g.hx*g.hy);
        out<<iteration<<','<<step<<','<<functional<<','<<residual<<','<<residual/bnorm<<','
           <<(reference.empty()?nan:std::sqrt(sums[1]*g.hx*g.hy))<<','<<(reference.empty()?nan:maxima[0])<<','
           <<(manufactured?std::sqrt(sums[2]*g.hx*g.hy):nan)<<','<<(manufactured?maxima[1]:nan)<<'\n';
    }
}
static int run(int argc,char** argv) {
    if(argc>1&&std::string(argv[1])=="--self-test") {
        const int M=argc>2?positive_int(argv[2]):80,N=argc>3?positive_int(argv[3]):80;
        distributed::self_test(M,N);return 0;
    }
    if(argc<3)throw std::invalid_argument("Usage: hybrid M N [delta] [solution.csv|-] [history.csv|-] [manufactured=0] [--reference csv] [--snapshots dir] [--snapshot-every n] [--layout csv] [--px n --py n] [--runtime csv]");
    const int M=positive_int(argv[1]),N=positive_int(argv[2]);
    const std::string tolerance=argc>3?argv[3]:"1e-9";std::size_t end=0;const double delta=std::stod(tolerance,&end);
    if(M<3||N<3||end!=tolerance.size()||!std::isfinite(delta)||delta<=0)
        throw std::invalid_argument("Require M,N >= 3 and finite delta > 0");
    const std::string solution=argc>4?argv[4]:"-",history=argc>5?argv[5]:"-",exact=argc>6?argv[6]:"0";
    if(exact!="0"&&exact!="1")throw std::invalid_argument("manufactured must be 0 or 1");
    const bool manufactured=exact=="1";
    std::string reference_name,snapshot_dir,layout_name,runtime_name;int snapshot_every=50,px=0,py=0;
    for(int a=7;a<argc;a+=2) {
        if(a+1==argc)throw std::invalid_argument("Missing option value");const std::string option=argv[a];
        if(option=="--reference")reference_name=argv[a+1];
        else if(option=="--snapshots")snapshot_dir=argv[a+1];
        else if(option=="--snapshot-every")snapshot_every=positive_int(argv[a+1]);
        else if(option=="--runtime")runtime_name=argv[a+1];
        else if(option=="--layout")layout_name=argv[a+1];
        else if(option=="--px")px=positive_int(argv[a+1]);
        else if(option=="--py")py=positive_int(argv[a+1]);
        else throw std::invalid_argument("Unknown option: "+option);
    }
    const Grid g(M,N,px,py);
    if(!layout_name.empty())distributed::save_layout(g,layout_name);
    if(!runtime_name.empty())distributed::save_runtime(g,runtime_name);
    if(g.size()>std::numeric_limits<std::size_t>::max()/(8*sizeof(double)))throw std::length_error("Grid too large");
    Vector x(g.size(),0),r(g.size(),0),z(g.size(),0),p(g.size(),0),ap(g.size(),0),b(g.size(),0),diag(g.size(),0);
    const double hx=g.hx,hy=g.hy,h=std::max(hx,hy),eps=h*h,ax=1/(hx*hx),ay=1/(hy*hy);
    #pragma omp parallel for collapse(2) schedule(static)
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j) {
        const int I=g.sx+i-1,J=g.sy+j-1;const auto k=g.index(i,j);
        const double xx=-3+I*hx,yy=J*hy;
        double fraction=problem::area(xx-hx/2,xx+hx/2,yy-hy/2,yy+hy/2)/(hx*hy);
        fraction=std::max(0.0,std::min(1.0,fraction));const double q=(1-fraction)/(eps*eps),v=std::sin(xx+yy);
        diag[k]=2*ax+2*ay+q;b[k]=(manufactured?2*v:fraction)+q*v;
        if(I==1)b[k]+=ax*std::sin(-3+yy);
        if(I==M-1)b[k]+=ax*std::sin(3+yy);
        if(J==1)b[k]+=ay*std::sin(xx);
        if(J==N-1)b[k]+=ay*std::sin(xx+5);
        r[k]=b[k];z[k]=r[k]/diag[k];p[k]=z[k];
    }
    int threads=1;
#ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        threads=omp_get_num_threads();
    }
#endif
    const Vector reference=reference_name.empty()?Vector():read_reference(g,reference_name);
    std::ofstream trace;
    if(history!="-"&&g.rank==0) {
        trace.open(history.c_str());if(!trace)throw std::runtime_error("Cannot write "+history);
        trace<<std::setprecision(17)<<"iteration,step_norm,functional,residual_norm,relative_residual,iter_error_l2,iter_error_max,exact_error_l2,exact_error_max\n";
    }
    const bool diagnostics=history!="-";
    double rho=dot(g,r,z);const double bnorm=std::sqrt(dot(g,b,b));
    double step=std::numeric_limits<double>::infinity(),Jold=0;
    int iteration=0,restarts=0;bool converged=false;const long long limit=static_cast<long long>(M-1)*(N-1);
    auto snapshot=[&](int k) {
        if(!snapshot_dir.empty()) {
            std::ostringstream name;name<<snapshot_dir<<"/snapshot_"<<std::setw(5)<<std::setfill('0')<<k<<".csv";
            save_solution(g,x,name.str());
        }
    };
    if(diagnostics)write_history(trace,g,0,std::numeric_limits<double>::quiet_NaN(),0,x,b,diag,ap,reference,manufactured,bnorm);
    snapshot(0);check(MPI_Barrier(g.comm),"Start barrier");const double start=MPI_Wtime();
    while(iteration<limit) {
        apply(g,p,diag,ap);const double den=dot(g,p,ap);
        if(!(den>0)||!(rho>0)||!std::isfinite(den))throw std::runtime_error("PCG breakdown");
        const double alpha=rho/den;double s2=0,rz=0,Jsum=0;
        #pragma omp parallel reduction(+:s2,rz,Jsum)
        {
            double compensation=0;
            #pragma omp for collapse(2) schedule(static)
            for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j) {
                const auto k=g.index(i,j);const double d=alpha*p[k];
                x[k]+=d;r[k]-=alpha*ap[k];z[k]=r[k]/diag[k];s2+=d*d;rz+=r[k]*z[k];
                const double term=(b[k]+r[k])*x[k]-compensation,total=Jsum+term;
                compensation=(total-Jsum)-term;Jsum=total;
            }
        }
        double sums[3]={s2,rz,Jsum};g.sum(sums,3);
        step=std::sqrt(sums[0]*hx*hy);const double next=sums[1]*hx*hy,Jnew=-0.5*sums[2]*hx*hy;++iteration;
        if(Jnew>Jold+256*std::numeric_limits<double>::epsilon()*std::max(1.0,std::abs(Jold))) {
            #pragma omp parallel for collapse(2) schedule(static)
            for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j){const auto k=g.index(i,j);x[k]-=alpha*p[k];}
            apply(g,x,diag,ap);
            #pragma omp parallel for collapse(2) schedule(static)
            for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j){const auto k=g.index(i,j);r[k]=b[k]-ap[k];z[k]=r[k]/diag[k];p[k]=z[k];}
            rho=dot(g,r,z);if(++restarts>20)throw std::runtime_error("Too many energy restarts");
            if(diagnostics)write_history(trace,g,iteration,step,Jold,x,b,diag,ap,reference,manufactured,bnorm);
            if(iteration%snapshot_every==0)snapshot(iteration);continue;
        }
        Jold=Jnew;
        if(diagnostics)write_history(trace,g,iteration,step,Jold,x,b,diag,ap,reference,manufactured,bnorm);
        if(iteration%snapshot_every==0)snapshot(iteration);
        if(step<delta) {
            apply(g,x,diag,ap);
            #pragma omp parallel for collapse(2) schedule(static)
            for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j){const auto k=g.index(i,j);r[k]=b[k]-ap[k];z[k]=r[k]/diag[k];}
            if(std::sqrt(dot(g,r,r))/bnorm<1e-8){converged=true;break;}
            #pragma omp parallel for collapse(2) schedule(static)
            for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j){const auto k=g.index(i,j);p[k]=z[k];}
            rho=dot(g,r,z);++restarts;continue;
        }
        const double beta=next/rho;
        #pragma omp parallel for collapse(2) schedule(static)
        for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j){const auto k=g.index(i,j);p[k]=z[k]+beta*p[k];}
        rho=next;
    }
    const double elapsed=g.maximum(MPI_Wtime()-start);snapshot(iteration);
    if(g.rank==0&&trace.is_open()&&!trace)throw std::runtime_error("History write failed");
    apply(g,x,diag,ap);double err2=0,errmax=0,norm2=0,rs2=0,Jtrue=0;
    #pragma omp parallel for collapse(2) reduction(+:err2,norm2,rs2,Jtrue) reduction(max:errmax) schedule(static)
    for(int i=1;i<=g.nx;++i)for(int j=1;j<=g.ny;++j) {
        const auto k=g.index(i,j);const double e=x[k]-std::sin(-3+(g.sx+i-1)*hx+(g.sy+j-1)*hy),rr=b[k]-ap[k];
        err2+=e*e;errmax=std::max(errmax,std::abs(e));norm2+=x[k]*x[k];rs2+=rr*rr;Jtrue+=x[k]*(0.5*ap[k]-b[k]);
    }
    double vals[4]={err2,norm2,rs2,Jtrue};g.sum(vals,4);errmax=g.maximum(errmax);
#ifdef _OPENMP
    const char* mode="hybrid";
#else
    const char* mode="mpi";
#endif
    const double nan=std::numeric_limits<double>::quiet_NaN();
    if(g.rank==0)std::cout<<std::setprecision(12)<<mode<<','<<M<<','<<N<<','<<g.processes<<','<<threads<<','<<g.px<<','<<g.py<<','
        <<iteration<<','<<elapsed<<','<<step<<','<<std::sqrt(vals[2]*hx*hy)/bnorm<<','<<std::sqrt(vals[1]*hx*hy)<<','<<vals[3]*hx*hy<<','
        <<restarts<<','<<converged<<','<<(manufactured?std::sqrt(vals[0]*hx*hy):nan)<<','<<(manufactured?errmax:nan)<<','<<eps<<','<<manufactured<<'\n';
    if(solution!="-")save_solution(g,x,solution);
    return converged?0:1;
}
int main(int argc,char** argv) {
    int provided,rank=0;
#ifdef _OPENMP
    const int required=MPI_THREAD_FUNNELED;
#else
    const int required=MPI_THREAD_SINGLE;
#endif
    if(MPI_Init_thread(&argc,&argv,required,&provided)!=MPI_SUCCESS)return 2;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_set_errhandler(MPI_COMM_WORLD,MPI_ERRORS_RETURN);
    if(provided<required){if(rank==0)std::cerr<<"Insufficient MPI thread support\n";MPI_Abort(MPI_COMM_WORLD,2);return 2;}
    try {const int status=run(argc,argv);MPI_Finalize();return status;}
    catch(const std::exception& e){std::cerr<<"Rank "<<rank<<": "<<e.what()<<'\n';MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
