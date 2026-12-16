#include "../../parallel/decomposition.hpp"
#include "../../parallel/problem.hpp"
#include <iostream>
#include <tuple>
#include <vector>
static void require(bool ok,const char* message) {
    if(!ok)throw std::runtime_error(message);
}
int main() {
    try {
        for(const auto dims:std::vector<std::pair<int,int> >{{20,20},{40,40},{80,80},{97,65},{400,600},{800,1200}})
            for(int processes:{1,2,4,8,16,32}) {
                const auto l=decomposition::choose(dims.first,dims.second,processes);
                require(decomposition::valid(l),"Invalid layout");
                std::vector<int> count(static_cast<std::size_t>(l.M+1)*(l.N+1),0);
                long long owned=0;
                for(int cx=0;cx<l.px;++cx)for(int cy=0;cy<l.py;++cy) {
                    const auto b=l.block(cx,cy);owned+=b.nx*b.ny;
                    for(int i=b.sx;i<b.sx+b.nx;++i)for(int j=b.sy;j<b.sy+b.ny;++j)
                        ++count[static_cast<std::size_t>(i)*(l.N+1)+j];
                }
                require(owned==static_cast<long long>(l.M-1)*(l.N-1),"Wrong unknown count");
                for(int i=0;i<=l.M;++i)for(int j=0;j<=l.N;++j)
                    require(count[static_cast<std::size_t>(i)*(l.N+1)+j]==
                            (i>0&&i<l.M&&j>0&&j<l.N?1:0),"Missing or duplicate ownership");
            }
        const auto two=decomposition::choose(80,80,2);
        require((two.px==1&&two.py==2)||(two.px==2&&two.py==1),"80x80/P2");
        bool rejected=false;try{decomposition::choose(80,80,4,1,4);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"Invalid forced aspect accepted");
        const double pi=std::acos(-1.0),expected=9*pi-18*std::acos(2.0/3)+4*std::sqrt(5.0);
        require(std::abs(problem::area(-3,3,0,5)-expected)<1e-11,"Geometry area");
        std::cout<<"PASS: 36 decompositions, unique complete ownership, geometric aspect, balanced unknown counts\n"
                 <<"PASS: odd 79x79 interior at P=2, invalid forced layout rejected, exact domain area\n";
        return 0;
    } catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
