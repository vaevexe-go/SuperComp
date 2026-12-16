#pragma once
#include <algorithm>
#include <cmath>
namespace problem {
using std::fmax;using std::fmin;using std::fabs;using std::sqrt;using std::asin;using std::pow;
/* Integral of sqrt(9-x*x). Break at all intersections with cell edges.
   On each resulting interval the clipped vertical length is a+b*sqrt(9-x*x).
   Thus the circle/cell intersection area is integrated analytically. */
static double primitive(double x) {
    x=fmax(-3.0,fmin(3.0,x));
    return 0.5*(x*sqrt(fmax(0.0,9-x*x))+9*asin(x/3));
}
static void add_root(double *cuts,int *n,double s,double a,double b) {
    if(s<0 || s>3) return;
    double r=sqrt(fmax(0.0,9-s*s));
    if(-r>a && -r<b) cuts[(*n)++]=-r;
    if(r>a && r<b) cuts[(*n)++]=r;
}
static double area(double x0,double x1,double y0,double y1) {
    double xmin=(x0<=0 && x1>=0)?0:fmin(fabs(x0),fabs(x1));
    double xmax=fmax(fabs(x0),fabs(x1));
    double ymin1=(y0<=2 && y1>=2)?0:fmin(fabs(y0-2),fabs(y1-2));
    double ymax1=fmax(fabs(y0-2),fabs(y1-2));
    double ymin2=(y0<=-2 && y1>=-2)?0:fmin(fabs(y0+2),fabs(y1+2));
    double ymax2=fmax(fabs(y0+2),fabs(y1+2));
    if(xmax*xmax+ymax1*ymax1<=9 && xmin*xmin+ymin2*ymin2>=9)
        return (x1-x0)*(y1-y0);
    if(xmin*xmin+ymin1*ymin1>=9 || xmax*xmax+ymax2*ymax2<=9)
        return 0;
    double a=fmax(-3,x0),b=fmin(3,x1),cuts[32]; int n=0;
    if(a>=b) return 0;
    cuts[n++]=a; cuts[n++]=b;
    if(a<0 && b>0) cuts[n++]=0;
    add_root(cuts,&n,2,a,b);
    for(int k=0;k<2;k++) {
        double y=k?y1:y0;
        add_root(cuts,&n,y-2,a,b);  /* top: 2+s=y */
        add_root(cuts,&n,2-y,a,b);  /* lower: 2-s=y */
        add_root(cuts,&n,y+2,a,b);  /* lower: s-2=y */
    }
    for(int i=1;i<n;i++) { double z=cuts[i]; int j=i; while(j>0 && cuts[j-1]>z){cuts[j]=cuts[j-1];j--;}cuts[j]=z; }
    double result=0;
    for(int i=0;i<n-1;i++) {
        double l=cuts[i],r=cuts[i+1],s=sqrt(fmax(0,9-pow((l+r)*0.5,2)));
        double hi=fmin(y1,2+s),lo=fmax(y0,fabs(s-2));
        if(hi<=lo || r<=l) continue;
        double c=y1,d=0;
        if(2+s<y1){c=2;d=1;}
        if(fabs(s-2)>y0){if(s>=2){c+=2;d-=1;}else{c-=2;d+=1;}}
        else c-=y0;
        result+=c*(r-l)+d*(primitive(r)-primitive(l));
    }
    return fmax(0,fmin((x1-x0)*(y1-y0),result));
}

inline bool inside(double x,double y) { return x*x+(y-2)*(y-2)<9 && x*x+(y+2)*(y+2)>9; }
}
