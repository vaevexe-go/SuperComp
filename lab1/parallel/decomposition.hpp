#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace decomposition {
struct Block {
    int cx,cy,x0,x1,y0,y1,sx,sy,nx,ny;
    int geometric_nx() const { return x1-x0+1; }
    int geometric_ny() const { return y1-y0+1; }
};
struct Layout {
    int M,N,px,py;
    std::vector<int> xcut,ycut;
    Block block(int cx,int cy) const {
        Block b={cx,cy,xcut[cx],xcut[cx+1],ycut[cy],ycut[cy+1],0,0,0,0};
        b.sx=std::max(1,b.x0);b.sy=std::max(1,b.y0);
        b.nx=b.x1-b.sx;b.ny=b.y1-b.sy;
        return b;
    }
};
inline std::vector<int> cuts(int intervals,int parts) {
    std::vector<int> result(parts+1,0);
    for(int k=0;k<parts;++k)
        result[k+1]=result[k]+intervals/parts+(k<intervals%parts);
    return result;
}
inline Layout make(int M,int N,int px,int py) {
    Layout l={M,N,px,py,cuts(M,px),cuts(N,py)};return l;
}
inline bool valid(const Layout& l) {
    int minx=std::numeric_limits<int>::max(),maxx=0,miny=minx,maxy=0;
    for(int x=0;x<l.px;++x)for(int y=0;y<l.py;++y) {
        const Block b=l.block(x,y);
        // Geometric domains include their physical or shared interfaces.
        if(b.nx<1||b.ny<1||2*b.geometric_nx()<b.geometric_ny()||
           b.geometric_nx()>2*b.geometric_ny())return false;
        minx=std::min(minx,b.nx);maxx=std::max(maxx,b.nx);
        miny=std::min(miny,b.ny);maxy=std::max(maxy,b.ny);
    }
    return maxx-minx<=1 && maxy-miny<=1;
}
inline Layout choose(int M,int N,int processes,int force_px=0,int force_py=0) {
    if(M<3||N<3||processes<1)throw std::invalid_argument("Invalid decomposition dimensions");
    if(force_px||force_py) {
        if(force_px<1||force_py<1||static_cast<long long>(force_px)*force_py!=processes)
            throw std::invalid_argument("--px and --py must be positive and multiply to processes");
        const Layout l=make(M,N,force_px,force_py);
        if(!valid(l))throw std::invalid_argument("Requested process grid violates geometric aspect or balance bounds");
        return l;
    }
    double best=std::numeric_limits<double>::infinity();Layout answer;
    for(int px=1;px<=processes;++px)if(processes%px==0) {
        const int py=processes/px;const Layout l=make(M,N,px,py);
        if(!valid(l))continue;
        const double ratio=(static_cast<double>(M)/px+1)/(static_cast<double>(N)/py+1);
        const double score=std::abs(std::log(ratio));
        if(score<best){best=score;answer=l;}
    }
    if(!std::isfinite(best))throw std::invalid_argument("No valid two-dimensional process grid");
    return answer;
}
}
