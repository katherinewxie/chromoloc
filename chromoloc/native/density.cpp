// Likelihood, gradient and evaluation of the chromosome density.
// Offsets are zero-based and checked by density.py. No file access.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
namespace {
constexpr int H=7, B=3, P=H*B;                 // terms, score basis, parameters
constexpr double pi=3.14159265358979323846;
constexpr double width[H]={.70,1.15,1.65,2.10,.70,1.15,1.65};   // micrometers
constexpr double decay[H]={0,0,0,0,.5,1./12,1./50};             // per megabase
enum Mode {REGIONAL,BEST_GENE,BEST_MAXIMUM,CHROMOSOME,UNSCORED};
struct Site {double x,y,score,mb,gene;};
struct Locus {double x1,y1,x2,y2,mb;};
inline double sq(double x){return x*x;}
inline double kernel(double r2,double var){return std::exp(-.5*r2/var)/(2*pi*var);}
inline double level(const Site&p){return std::clamp(p.score*10.,0.,10.);}
inline double poly(const double*w,double q){return w[0]+q*(w[1]+q*w[2]);}
// Leading maximum at a genomic query. Ties go to the first.
inline int leading(const Site*p,int n,double mb){
    int k=0;double top=-std::numeric_limits<double>::infinity();
    for(int i=0;i<n;i++){
        double v=p[i].score*std::exp(-std::abs(p[i].mb-mb)/20.);
        if(v>top){k=i;top=v;}
    }
    return k;
}
inline bool used(int mode,const Site*p,int i,int top){
    return mode==BEST_GENE?p[i].gene==p[top].gene:mode==BEST_MAXIMUM?i==top:true;
}
}
// For every locus: summed kernels at both DNA positions, and total weights.
// out is [loci][3][P]. The prediction is linear in the parameters.
extern "C" void design(int maps,const int*so,const int*lo,const Site*sites,const Locus*loci,
                       int mode,double*out,int*top){
    #pragma omp parallel for schedule(static)
    for(int b=0;b<maps;b++){
        const Site*p=sites+so[b];const int n=so[b+1]-so[b];
        for(int j=lo[b];j<lo[b+1];j++){
            const Locus r=loci[j];
            const int k=leading(p,n,r.mb);top[j]=so[b]+k;
            double*a=out+3*P*j;std::fill(a,a+3*P,0.);
            for(int i=0;i<n;i++){
                if(!used(mode,p,i,k))continue;
                const double d=std::abs(p[i].mb-r.mb),q=mode==UNSCORED?0.:level(p[i]);
                const double r1=sq(p[i].x-r.x1)+sq(p[i].y-r.y1),r2=sq(p[i].x-r.x2)+sq(p[i].y-r.y2);
                for(int h=0;h<H;h++){
                    double w=h<4?1.:mode==CHROMOSOME?0.:std::exp(-d*decay[h]);
                    const double g=kernel(r1,sq(width[h])),l=kernel(r2,sq(width[h]));
                    for(int u=0;u<B;u++,w*=q){
                        a[B*h+u]+=w*g;a[P+B*h+u]+=w*l;a[2*P+B*h+u]+=w;
                    }
                }
            }
        }
    }
}
// Negative weighted log score and its gradient, summed within fixed chunks
// so that the result does not depend on the number of threads.
extern "C" void objective(int chunks,int n,const double*A,const double*base,const double*mass,
                          const double*w,double*out){
    #pragma omp parallel for schedule(static)
    for(int b=0;b<chunks;b++){
        double*v=out+b*(P+1);std::fill(v,v+P+1,0.);
        for(int j=int(1LL*b*n/chunks);j<int(1LL*(b+1)*n/chunks);j++){
            if(!mass[j])continue;
            const double*a=A+3*P*j;
            double r=base[2*j],s=base[2*j+1],t=1.;
            for(int i=0;i<P;i++){r+=w[i]*a[i];s+=w[i]*a[P+i];t+=w[i]*a[2*P+i];}
            v[0]+=mass[j]*(std::log(t)-.5*(std::log(r)+std::log(s)));
            const double br=.5*mass[j]/r,bs=.5*mass[j]/s,bt=mass[j]/t;
            for(int i=0;i<P;i++)v[1+i]+=bt*a[2*P+i]-br*a[i]-bs*a[P+i];
        }
    }
}
// Ordering of two loci. For each pair of loci in a separation band, ask whether
// the observed DNA scores higher under the matching maps than after exchanging
// the two genomic labels. var holds the squared width of the central Gaussian
// for every queried locus. out is [maps][bands][2], pairs and correct pairs.
extern "C" void order(int maps,const int*so,const int*lo,const Site*sites,const Locus*loci,
                      const double*var,const double*coef,int mode,const double*near,
                      int bands,const double*low,const double*high,const double*reach,double*out){
    #pragma omp parallel for schedule(dynamic,32)
    for(int b=0;b<maps;b++){
        const int n=so[b+1]-so[b],m=lo[b+1]-lo[b];
        if(m<2)continue;
        const Site*p=sites+so[b];const Locus*r=loci+lo[b];const double*w=coef+P*b;
        using Two=std::array<double,2>;
        std::vector<Two> k(size_t(n)*H*m),y(m);std::vector<double> score(size_t(m)*m);
        for(int i=0;i<n;i++)for(int h=0;h<H;h++)for(int l=0;l<m;l++)
            k[(size_t(i)*H+h)*m+l]={kernel(sq(p[i].x-r[l].x1)+sq(p[i].y-r[l].y1),sq(width[h])),
                                    kernel(sq(p[i].x-r[l].x2)+sq(p[i].y-r[l].y2),sq(width[h]))};
        for(int j=0;j<m;j++){
            const double s=var[lo[b]+j];
            for(int l=0;l<m;l++)y[l]={kernel(sq(r[l].x1)+sq(r[l].y1),s),kernel(sq(r[l].x2)+sq(r[l].y2),s)};
            const int top=leading(p,n,r[j].mb);
            for(int i=0;i<n;i++){
                if(!used(mode,p,i,top))continue;
                const double q=level(p[i]),d=std::abs(p[i].mb-r[j].mb);
                for(int h=0;h<H;h++){
                    const double a=poly(w+B*h,q)*(h<4?1.:std::exp(-d*decay[h]));
                    if(a==0)continue;
                    const Two*v=&k[(size_t(i)*H+h)*m];
                    for(int l=0;l<m;l++){y[l][0]+=a*v[l][0];y[l][1]+=a*v[l][1];}
                }
            }
            // The normalizer of each query cancels in the comparison below.
            for(int l=0;l<m;l++)score[size_t(j)*m+l]=.5*(std::log(y[l][0])+std::log(y[l][1]));
        }
        for(int j=0;j<m;j++)for(int l=0;l<j;l++){
            // Locus midpoints are multiples of half a base pair.
            const double gap=std::round(std::abs(r[j].mb-r[l].mb)*2.e6)/2.e6;
            const double v=score[size_t(j)*m+j]+score[size_t(l)*m+l]-score[size_t(j)*m+l]-score[size_t(l)*m+j];
            const double win=std::abs(v)<=1.e-10?.5:v>0?1.:0.;
            const double far=std::min(near[lo[b]+j],near[lo[b]+l]);
            for(int u=0;u<bands;u++)if(gap>low[u]&&gap<=high[u]&&far>reach[u]){
                double*o=out+(size_t(b)*bands+u)*2;o[0]+=1;o[1]+=win;
            }
        }
    }
}
// Log score when only the leading 1, 2 or 4 genes are kept, without refitting.
extern "C" void leading_genes(int maps,const int*so,const int*lo,const Site*sites,const Locus*loci,
                              const double*base,const double*coef,double*out){
    #pragma omp parallel for schedule(static)
    for(int b=0;b<maps;b++){
        const Site*p=sites+so[b];const int n=so[b+1]-so[b];const double*w=coef+P*b;
        std::vector<std::pair<double,int>> rank(n);
        for(int j=lo[b];j<lo[b+1];j++){
            const Locus r=loci[j];
            for(int i=0;i<n;i++)rank[i]={-p[i].score*std::exp(-std::abs(p[i].mb-r.mb)/20.),i};
            std::sort(rank.begin(),rank.end());
            double seen[4];int k=0;
            for(auto&v:rank){
                const double g=p[v.second].gene;
                if(std::find(seen,seen+k,g)==seen+k)seen[k++]=g;
                if(k==4)break;
            }
            double f[3][3];for(auto&a:f){a[0]=base[2*j];a[1]=base[2*j+1];a[2]=1.;}
            for(int i=0;i<n;i++){
                const int ix=std::find(seen,seen+k,p[i].gene)-seen;
                if(ix==k)continue;
                const double d=std::abs(p[i].mb-r.mb),q=level(p[i]);
                const double r1=sq(p[i].x-r.x1)+sq(p[i].y-r.y1),r2=sq(p[i].x-r.x2)+sq(p[i].y-r.y2);
                for(int h=0;h<H;h++){
                    const double a=poly(w+B*h,q)*(h<4?1.:std::exp(-d*decay[h]));
                    const double x=a*kernel(r1,sq(width[h])),y=a*kernel(r2,sq(width[h]));
                    for(int u=(ix==0?0:ix==1?1:2);u<3;u++){f[u][0]+=x;f[u][1]+=y;f[u][2]+=a;}
                }
            }
            for(int u=0;u<3;u++)out[3*j+u]=.5*(std::log(f[u][0])+std::log(f[u][1]))-std::log(f[u][2]);
        }
    }
}
// Score the DNA of chromosome target[b] under the chromosome-wide map of
// chromosome source[b] of the same cell.
extern "C" void other_chromosome(int pairs,const int*target,const int*source,const int*so,const int*lo,
                                 const Site*sites,const Locus*loci,const double*base,const double*coef,double*out){
    #pragma omp parallel for schedule(static)
    for(int b=0;b<pairs;b++){
        const int u=source[b],v=target[b],m=lo[v+1]-lo[v];
        const double*w=coef+P*u;double total=1.;
        std::vector<double> y(base+2*lo[v],base+2*lo[v+1]);
        for(int i=so[u];i<so[u+1];i++)for(int h=0;h<4;h++){
            const Site z=sites[i];const double a=poly(w+B*h,level(z));
            if(a==0)continue;
            total+=a;
            for(int j=0;j<m;j++){
                const Locus r=loci[lo[v]+j];
                y[2*j]+=a*kernel(sq(z.x-r.x1)+sq(z.y-r.y1),sq(width[h]));
                y[2*j+1]+=a*kernel(sq(z.x-r.x2)+sq(z.y-r.y2),sq(width[h]));
            }
        }
        double s=0.;for(double a:y)s+=std::log(a);
        out[b]=s/(2*m)-std::log(total);
    }
}
