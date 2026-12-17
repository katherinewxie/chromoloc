// Local maxima of RNA density, crowding by other chromosomes, and tree inference.
// DNA is never an input to this file.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
// RNA maxima. Detections of one gene on consecutive planes are first averaged.
namespace {
struct P {
    double x=0,y=0,z=0;
    P operator+(P v) const{return {x+v.x,y+v.y,z+v.z};}
    P operator-(P v) const{return {x-v.x,y-v.y,z-v.z};}
    P operator*(double d) const{return {x*d,y*d,z*d};}
    double xy() const{return x*x+y*y;}
    double norm() const{return xy()+.64*z*z;}
};
struct UF{
    std::vector<int> a;
    UF(int n):a(n){std::iota(a.begin(),a.end(),0);}
    int get(int j){while(a[j]!=j){a[j]=a[a[j]];j=a[j];}return j;}
    void link(int i,int j){a[get(i)]=get(j);}
};
struct Station{
    P p;int g=0,n=0;
};
struct Target{
    P center;
    int n=0,tight=0,total=0,broad=0,axial=0,other=0,genes=0,sparse=0;
    double kernel=0,min_dist=10,var=0,rad=0;
};
constexpr int SITE=23;
void evaluate(const std::vector<Station>&p,int first,int last,const int* chr,int unit,int nraw,float* dst){
    const int size=last-first;
    // Leave the entire tested chromosome out of background and mask
    // statistics, also when the target gene will be withheld.
    P mean{};double norm=0,sdz=0;
    int n=0,chrom=chr[p[first].g];
    for(auto &v:p)if(chr[v.g]!=chrom){
        mean=mean+v.p;norm+=v.p.xy();sdz+=v.p.z*v.p.z;n++;
    }
    if(n)mean=mean*(1./n);
    double scale=n?sqrt(std::max(0.,norm/n-mean.xy())):0.;
    double zs=n?sqrt(std::max(0.,sdz/n-mean.z*mean.z)):0.;
    std::vector<Target> q(size);
    for(int i=first;i<last;i++){
        auto &t=q[i-first];
        auto center=p[i].p;
        P w{};
        for(int j=first;j<last;j++){
            auto v=p[j].p-center;
            double r=v.norm(),k=r<6.?std::exp(-r/(2*.6*.6)):0;
            t.n+=r<=1.5*1.5;t.tight+=r<=.8*.8;t.total+=r<=1.5*1.5?p[j].n:0;
            t.broad+=r<=2.25*2.25;
            if(i!=j)t.min_dist=std::min(t.min_dist,std::sqrt(r));
            if(r<=2.25&&v.xy()<=.15*.15)t.axial++;
            w=w+p[j].p*k;
            t.kernel+=k;
            t.var+=k*r;
        }
        t.var/=t.kernel;
        t.center=w*(1./t.kernel);
        // Focuses outside the candidate gene reflect the local detection
        // opportunity and mask deformation. Count each non-target gene once.
        int prev=-1;
        for(auto &v:p)if(chr[v.g]!=chrom){
            auto delta=v.p-t.center;
            double u=delta.xy();
            if(u<2.25){
                t.sparse++;
                if(delta.norm()<=2.25){
                    t.other++;
                    if(prev!=v.g){t.genes++;prev=v.g;}
                }
            }
        }
    }
    for(int i=first;i<last;i++){
        auto &t=q[i-first];
        double top_other=0;
        int dom=0;
        for(int j=first;j<last;j++)if(i!=j){
            auto &s=q[j-first];
            if((s.center-t.center).xy()>=2.25*2.25)top_other=std::max(top_other,s.kernel);
            if((s.center-t.center).norm()<=1.2*1.2 &&
               (s.kernel>t.kernel+1.e-10 || (std::abs(s.kernel-t.kernel)<=1.e-10 && j<i)))dom++;
        }
        double v[SITE]={double(unit),double(p[i].g),t.center.x,t.center.y,t.center.z,
             double(nraw),double(size),double(p[i].n),double(t.n),double(t.tight),double(t.total),
             double(t.axial),t.kernel,t.var,t.min_dist,double(t.other),double(t.genes),double(t.sparse),
             double(n),scale,(t.center.z-mean.z)/std::max(.5,zs),top_other,double(dom)};
        for(int j=0;j<SITE;j++)dst[SITE*i+j]=float(v[j]);
    }
}
}
extern "C" int maxima(int nc,const int*o,const float* x,const uint16_t* g,const int*chr,float* output){
    int n=0;
    for(int h=0;h<nc;h++){
        std::vector<Station> points;
        std::vector<std::array<int,3>> ranges;
        for(int a=o[h],b;a<o[h+1];a=b){
            b=a+1;
            while(b<o[h+1]&&g[b]==g[a])b++;
            if(a!=o[h]&&g[a]<g[a-1])return -1;
            int m=b-a;
            std::vector<P> v(m);
            UF paths(m);
            for(int i=0;i<m;i++){
                int k=(a+i)*3;
                v[i]={x[k],x[k+1],x[k+2]};
                for(int j=0;j<i;j++){
                    P d=v[i]-v[j];
                    if(std::abs(d.z)==1&&d.xy()<=.04)paths.link(i,j);
                }
            }
            std::vector<Station> list(m);
            for(int i=0;i<m;i++){
                auto &p=list[paths.get(i)];
                p.p=p.p+v[i];p.n++;p.g=g[a];
            }
            int start=points.size();
            for(auto &z:list)if(z.n>0){
                z.p=z.p*(1./z.n);
                points.push_back(z);
            }
            ranges.push_back({start,int(points.size()),m});
        }
        for(auto r:ranges)evaluate(points,r[0],r[1],chr,h,r[2],output+n*SITE);
        n+=points.size();
    }
    return n;
}
// Local density and angular variation of unrelated RNA stations only.
namespace {
constexpr int CROWD=25;
struct Accum {
    double x=0,y=0,z=0,count=0;
    void add(double a,double b,double c){
        x+=a;y+=b;z+=c;count++;
    }
    void emit(float *v,double a,double b,double c){
        double scale=1./std::max(1.,count);
        double r=std::max(.15,std::sqrt(a*a+b*b));
        v[0]=count;
        v[1]=std::sqrt(x*x+y*y+z*z)*scale;
        v[2]=(x*a+y*b)/r*scale;
        v[3]=z*(c>=0?1.:-1.)*scale;
        v[4]=std::abs(x*b-y*a)/r*scale;
    }
};
}
extern "C" int crowding(int cells,const int*o,const float*xyz,const int*ch,const int*dom,
                       const float*depth,float*dest){
    int out=0;
    for(int h=0;h<cells;h++)for(int i=o[h];i<o[h+1];i++)if(dom[i]==0){
        float *w=dest+CROWD*out++;
        double a=xyz[3*i],b=xyz[3*i+1],c=xyz[3*i+2];
        Accum near,core,far;
        double closest=25;
        std::fill(w,w+CROWD,0);
        for(int j=o[h];j<o[h+1];j++)if(ch[i]!=ch[j]){
            double x=xyz[3*j]-a,y=xyz[3*j+1]-b,z=.8*(xyz[3*j+2]-c);
            double lateral=x*x+y*y;
            double v=lateral+z*z;
            closest=std::min(closest,v);
            w[6]+=(lateral<=.5625);
            w[7]+=(lateral<2.25);
            w[8]+=(lateral>=4.&&lateral<=9.);
            if(v>9.)continue;
            w[0]+=v<=.09;w[1]+=v<=.5625;w[2]+=v<=2.25;w[3]+=v<=4.;w[4]+=v<=6.25;w[5]++;
            if(v<=2.25)near.add(x,y,z);
            if(v>.25&&v<=4.)core.add(x,y,z);
            if(v>4.)far.add(x,y,z);
        }
        w[9]=std::sqrt(closest);
        near.emit(w+10,a,b,depth[i]);
        core.emit(w+15,a,b,depth[i]);
        far.emit(w+20,a,b,depth[i]);
    }
    return out;
}

extern "C" int predict_trees(int n, int p, int ntrees, int count,
                             const double *x, const int *fold,
                             const double *bias, const int *roots,
                             const double *table, float *result) {
    for (int i=0; i<n; ++i) {
        const int k=fold[i];
        if (k<0 || k>=5) return -1;
        double y=bias[k];
        for (int j=0; j<ntrees; ++j) {
            int id=roots[k*ntrees+j], depth=0;
            for (;;) {
                if (id<0 || id>=count || ++depth>64) return -2;
                const double *v=table+4LL*id;
                if (v[0]==-1.) {y+=v[1]; break;}
                if (!(v[0]>=0 && v[0]<p)) return -3;
                const double next=v[x[1LL*p*i+int(v[0])]<=v[1]?2:3];
                if (!(next>=0 && next<count)) return -4;
                id=int(next);
            }
        }
        if (!std::isfinite(y)) return -5;
        result[i]=float(y);
    }
    return 0;
}
