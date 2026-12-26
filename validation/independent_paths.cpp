// Continuous-time free-trajectory verification without analytic demand or grid recurrences.
// Standalone C++17. Reads one record per chain: nine velocities followed by eight gaps.
// The modest numerical clearance buffer (1e-12 metres) is separate from the paper solver.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <iomanip>
#include <limits>
#include <cassert>
using Real=long double;
constexpr Real weak=3.L;
constexpr Real strong=7.L;
constexpr Real tick=0.2L;
constexpr Real eps=1.e-12L;
struct Car {
    Real start,speed,d1,d2,b;
    Car(Real start_,Real speed_,Real interval,Real last): start(start_),speed(speed_),b(last) {
        Real phase=std::min(interval,speed/weak);
        d1=start+phase;
        d2=d1+std::max(0.L,speed-phase*weak)/b;
    }
    Real position(Real t) const {
        auto u=std::max(0.L,std::min(t,d1)-start);
        auto w=std::max(0.L,std::min(t,d2)-d1);
        return speed*std::min(start,t)+u*(speed-weak*u/2)+(speed-weak*u-b*w/2)*w;
    }
    Real velocity(Real t) const {
        if (t>=d2) return 0.L;
        if (t<=start) return speed;
        return speed-weak*(std::min(t,d1)-start)-b*std::max(t-d1,0.L);
    }
};
Real min_gap(const Car& lead,const Car& back,Real gap) {
    std::array<Real,7> nodes {0.L,lead.start,lead.d1,lead.d2,back.start,back.d1,back.d2};
    std::sort(nodes.begin(),nodes.end());
    auto clear=[&](Real t){return gap+lead.position(t)-back.position(t);};
    auto slope=[&](Real t){return lead.velocity(t)-back.velocity(t);};
    Real best=gap;
    for(int i=1;i<7;++i) {
        auto s=nodes[i-1],t=nodes[i];
        if(t<=s)continue;
        auto v0=slope(s),v1=slope(t);
        if(v0<0 && v1>0) {
            Real zero=s-v0*(t-s)/(v1-v0);
            best=std::min(best,clear(zero));
        }
        best=std::min(best,clear(t));
    }
    return best;
}
enum Kind {C,D,S,T,X,M,U};
using Array=std::array<Real,9>;
int score(const Array& v,const Array& g,Kind kind) {
    Car lead(0,v[0],0,weak);
    for(int j=1;j<=8;++j) {
        auto make=[&](Real a) {
            if(kind==S)return Car(j,v[j],v[j]*(1-a)/weak,strong);
            if(kind==C || kind==D || kind==U)return Car(j,v[j],0.L,weak+(strong-weak)*a);
            if(kind==T)return Car(j,v[j],a,strong);
            // M and X are sustained with equivalent stopping distance, derived
            // by linear interpolation between endpoint distances.
            Real lo=v[j]*v[j]/(2*weak),hi=v[j]*v[j]/(2*strong);
            auto b=v[j]*v[j]/(2*((1-a)*lo+a*hi));
            return Car(j,v[j],0.L,b);
        };
        auto ok=[&](const Car& c){return min_gap(lead,c,g[j])>eps;};
        if(kind==C || kind==S) {
            if(ok(make(0.L))){lead=make(0.L);continue;}
            if(!ok(make(1.L))) return j-1;
            Real l=0,h=1;
            for(int iter=0;iter<64;++iter) {
                Real mid=(l+h)/2;
                if(ok(make(mid)))h=mid;
                else l=mid;
            }
            lead=make(h);
        } else {
            // Exhaust candidate actions from weakest to strongest.
            const auto k=kind==D ? 1 : (int)std::ceil(v[j]/weak/tick-1.e-15L);
            bool success=false;
            for(int i=0;i<=k;++i) {
                auto dt=(k-i)*tick;
                Real fraction=(Real)i/k;
                if(kind==T) fraction=dt;
                if(kind==M) {
                    Real u=std::min(dt,v[j]/weak);
                    Real vv=std::max(0.L,v[j]-weak*u);
                    Real dist=u*(v[j]+vv)/2+vv*vv/(2*strong);
                    auto b_from_endpoint=v[j]*v[j]/(2*dist);
                    auto cand=Car(j,v[j],0.L,b_from_endpoint);
                    if(ok(cand)) {lead=cand;success=true;break;}
                } else {
                    auto cand=make(fraction);
                    if(ok(cand)) {lead=cand;success=true;break;}
                }
            }
            if(!success)return j-1;
        }
    }
    return 8;
}
int main(){
    assert(std::numeric_limits<Real>::digits>53);
    Array v,g,w;
    g.fill(0);
    while(std::cin>>v[0]) {
        for(int j=1;j<=8;++j){std::cin>>v[j];assert(v[j]>0);}
        for(int j=1;j<=8;++j){std::cin>>g[j];assert(g[j]>0);}
        assert(std::cin);
        auto buffer=v;std::sort(buffer.begin(),buffer.end());
        w.fill(buffer[4]);
        bool first=true;
        for(auto family:{C,D,S,T,X,M,U}) {
            if(!first)std::cout<<",";
            first=false;
            std::cout<<score(w,g,family);
        }
        for(auto family:{C,D,S,T,X})std::cout<<","<<score(v,g,family);
        std::cout<<"\n";
    }
    return 0;
}
