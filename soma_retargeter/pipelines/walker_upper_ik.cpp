// Walker aligned nofinger. Arm IK in the waist frame; lengths in metres, angles in radians.
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using V = Eigen::Vector3d;
using R = Eigen::Matrix3d;
using Q = Eigen::Matrix<double,7,1>;
using H = Eigen::Matrix<double,7,7>;
using J = Eigen::Matrix<double,3,7>;
using RowMat = Eigen::Matrix<float,3,3,Eigen::RowMajor>;
constexpr double deg = M_PI / 180.;
R X(double a) { double c=cos(a),s=sin(a); R m; m<<1,0,0,0,c,-s,0,s,c;return m; }
R Y(double a) { double c=cos(a),s=sin(a); R m; m<<c,0,s,0,1,0,-s,0,c;return m; }
R Z(double a) { double c=cos(a),s=sin(a); R m; m<<c,-s,0,s,c,0,0,0,1;return m; }
V unit(const V& a, const V& backup) {return a.squaredNorm()>1e-14 ? a.normalized() : backup;}
V marker(const float* p,int i){ return Eigen::Map<const Eigen::Vector3f>(p+3*i).cast<double>(); }
R rotation(const float* p,int i){return Eigen::Map<const RowMat>(p+51+9*i).cast<double>();}
R pelvis(const float* p){return Z(p[6]*deg)*Y(p[5]*deg)*X(p[4]*deg);}
V zyx(const R& r) {
    return V(atan2(r(1,0),r(0,0)),atan2(-r(2,0),hypot(r(0,0),r(1,0))),atan2(r(2,1),r(2,2)));
}
// Project onto the bounded-speed set on each side, then apply a symmetric triangular FIR.
// Each pass and their convex average preserve the angle and velocity bounds.
void filter(float* rows, int n, int col, double vmax, double hz) {
    const double step = .98*vmax/hz;
    std::vector<double> x(n);
    for (int t=0;t<n;t++) {
        double value=rows[t*37+col];
        x[t]=t ? std::clamp(value,x[t-1]-step,x[t-1]+step) : value;
    }
    double back=rows[(n-1)*37+col];
    for (int t=n-1;t>=0;t--) {
        back=std::clamp(double(rows[t*37+col]),back-step,back+step);
        x[t]=.5*(back+x[t]);
    }
    int width=std::clamp(int(std::lround(hz/30)),1,12);
    for (int t=0;t<n;t++) {
        double total=0;
        for(int j=1-width;j<width;j++) total+=(width-std::abs(j))*x[std::clamp(t+j,0,n-1)];
        rows[t*37+col]=float(total/(width*width));
    }
}

struct Target {V u,f; R hand;};
struct Pose {
    V e,w,foreOrigin,pitchOrigin;
    R upper,elbow,fore,hand;
    J axes;
    Pose(const Q& q,const R& tilt) {
        const R pitch=tilt*Y(q[0]),roll=pitch*X(q[1]);
        upper=roll*Z(q[2]); elbow=upper*Y(q[3]); fore=elbow*Z(q[4]);
        const R wrist=fore*Y(q[5]); hand=wrist*X(q[6]);
        e=upper*V(.02,0,-.30);
        foreOrigin=e+elbow*V(-.02,0,-.0543);
        pitchOrigin=foreOrigin-.1887*fore.col(2);
        w=pitchOrigin-.02*wrist.col(2);
        axes<<tilt.col(1),pitch.col(0),roll.col(2),upper.col(1),elbow.col(2),fore.col(1),wrist.col(0);
    }
    J pointJac(const V& p,int n) const {
        J j=J::Zero();
        for(int k=0;k<n;k++) {
            V v=p;
            if(k==3)v-=e;
            if(k==4)v-=foreOrigin;
            if(k==5)v-=pitchOrigin;
            if(k==6)v-=w;
            j.col(k)=axes.col(k).cross(v);
        }
        return j;
    }
};
struct Arm {
    double sign,collision,orientation;
    R tilt,palm;
    V shoulder;
    Q lo,hi,rest,reg,step;
    Arm(int s,const double* basis,double hz,double avoid,double orient):sign(1-2*s),collision(avoid),orientation(orient) {
        tilt=X(sign*2*atan2(.0436192,.999048));
        shoulder=V(0,sign*.1444,.37712)+tilt*V(0,sign*.068,0);
        palm=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(basis+9*s);
        lo<<-170,(s?-150:-15),-170,-150,-170,-45,(s?-75:-95);
        hi<<170,(s?15:150),170,15,170,60,(s?95:75);
        lo=(lo.array()+1.0)*deg; hi=(hi.array()-1.0)*deg;
        rest<<0,sign*10,-sign*30,-30,sign*10,0,0;rest*=deg;
        reg<<.020,.016,.021,.016,.020,.018,.020;
        step<<528,228,300,300,600,432,432;step*=deg/hz;
    }
    Target target(const float* h,const R& inv,int s) const {
        const int i=5+6*s;
        V a=marker(h,i),b=marker(h,i+1),c=marker(h,i+2);
        V u=unit(inv*(b-a),-V::UnitZ()),f=unit(inv*(c-b),u);
        V l=unit(inv*(marker(h,i+4)-c),f),edge=inv*(marker(h,i+3)-marker(h,i+5));
        V r=unit(edge-l*edge.dot(l),l.unitOrthogonal());
        R axes;axes<<l,r,l.cross(r);
        return {u*.3006659276,f*.263,axes*palm.transpose()};
    }
    Q initial(const Target& g) const {
        V z=-g.u.normalized(); V x=unit(g.f-z*g.f.dot(z),z.unitOrthogonal());
        R orient;orient<<x,z.cross(x),z; R r=tilt.transpose()*orient;
        Q q;
        q[0]=atan2(r(0,2),r(2,2));q[1]=asin(std::clamp(-r(1,2),-1.,1.));q[2]=atan2(r(1,0),r(1,1));
        q[3]=-acos(std::clamp(g.u.normalized().dot(g.f.normalized()),-1.,1.));
        q.tail<3>()=zyx((orient*Y(q[3])).transpose()*g.hand);
        return q.cwiseMax(lo).cwiseMin(hi);
    }
    // A rounded torso envelope and sampled link capsules. Final meshes are tested separately.
    double clearance(const Pose& p,H& h,Q& rhs) const {
        double cost=0;
        auto point=[&](const V& offset, double radius, int n){
            V v=shoulder+offset;
            if(std::abs(v.y())>.181+radius || std::abs(v.x())>.176+radius || v.z()<-.1 || v.z()>.64)return;
            v.x()-=.007;
            v.z()-=std::clamp(v.z(),.086,.398);
            V scale(1./(.166+radius),1./(.174+radius),1./(.15+radius));
            V d=v.cwiseProduct(scale);
            if(d.squaredNorm()>=1)return;
            const double l=d.norm();
            V normal=unit(d.cwiseProduct(scale),V(0,sign,0));
            const double gap=(1.-l)*(.157+radius);
            Q j=p.pointJac(offset,n).transpose()*normal;
            const double k=collision*collision;
            h.noalias()+=k*j*j.transpose();rhs.noalias()+=k*gap*j;cost+=k*gap*gap;
        };
        for(int a=0;a<5;a++)point(p.upper*V(.008,0,-.108-.042*a),.055,3);
        point(p.e,.060,3);
        for(int a=0;a<5;a++)point(p.foreOrigin-p.fore.col(2)*(.047*a),.057,5);
        point(p.w,.050,6);point(p.w-p.hand.col(2)*.042,.046,7);
        return cost;
    }
    double iterate(Q& q,const Target& g,const Q& lower,const Q& upper,int num) const {
        const Q penalty=reg.array().square();
        for(int it=0;;it++) {
            Pose p(q,tilt);
            J je=p.pointJac(p.e,3),jw=p.pointJac(p.w,6);
            V de=g.u-p.e,df=g.f-(p.w-p.e);
            Eigen::Quaterniond rot(g.hand*p.hand.transpose());
            if(rot.w()<0)rot.coeffs()*=-1;
            double mag=rot.vec().norm();
            V dr=rot.vec()*(mag<1e-7 ? 2. : 2*atan2(mag,rot.w())/mag);
            H h=H::Zero();Q rhs=Q::Zero();
            double cost=collision>0 ? clearance(p,h,rhs) : 0.;
            auto task=[&](const J& j,const V& e,double weight){
                const double k=weight*weight;
                cost+=k*e.squaredNorm();
                h.noalias()+=k*j.transpose()*j;rhs.noalias()+=k*j.transpose()*e;
            };
            task(je,de,.92);task(jw,de+df,1.35);task(jw-je,df,.70);task(p.axes,dr,orientation);
            cost+=(reg.array()*(rest-q).array()).square().sum();
            if(it==num)return cost;
            h.diagonal().array()+=penalty.array()+.0016;
            rhs.array()+=penalty.array()*(rest-q).array();
            Q delta=h.llt().solve(rhs);
            // Remove outward components at active bounds, then resolve the free axes.
            bool changed=false;
            for(int k=0;k<7;k++) {
                if((q[k]<=lower[k]+1e-7 && delta[k]<0) || (q[k]>=upper[k]-1e-7 && delta[k]>0)) {
                    h.row(k).setZero();h.col(k).setZero();h(k,k)=1;rhs[k]=0;changed=true;
                }
            }
            if(changed)delta=h.llt().solve(rhs);
            delta*=.88/std::max(1.,delta.cwiseAbs().maxCoeff()/.55);
            Q next=(q+delta).cwiseMax(lower).cwiseMin(upper);
            if((next-q).squaredNorm()<1e-9)return cost;
            q=next;
            if(num<=3 && it+1==num)return cost;
        }
    }
};

void solve(float* w,const float* human,int n,const double* palm,double hz,double avoid,double orient,int iters) {
    R axes;axes<<0,0,1,1,0,0,0,1,0;
    // Project the human torso rotation onto the one available waist axis in the pelvis frame.
    for(int t=0;t<n;t++) {
        float* a=w+37*t;const float* h=human+78*t;
        R r=pelvis(a).transpose()*rotation(h,1)*axes;
        double yaw=atan2(r(1,0)-r(0,1),r(0,0)+r(1,1)+.06);
        // Distribute a large gaze turn across neck and waist. Fade near vertical gaze,
        // where azimuth is poorly defined. Never create a large torso turn to chase it.
        const R face=Z(-yaw)*pelvis(a).transpose()*rotation(h,2)*axes;
        double gaze=atan2(face(1,0),face(0,0));
        double available=std::max(0.,25*deg-acos(std::clamp(((Z(-yaw)*r).trace()-1)*.5,-1.,1.)));
        double excess=std::max(0.,std::abs(gaze)-77*deg);
        double shift=std::min(.8*excess,available)*std::min(1.,1.7*hypot(face(0,0),face(1,0)));
        yaw+=std::copysign(shift,gaze);
        if(t && std::abs(yaw-(a-37)[19]*deg)>M_PI)yaw+=yaw<0?2*M_PI:-2*M_PI;
        a[19]=std::clamp(yaw/deg,-169.,179.);
    }
    filter(w,n,19,528,hz);
    Arm arms[2]={{0,palm,hz,avoid,orient},{1,palm,hz,avoid,orient}};
    Q prev[2];
    for(int t=0;t<n;t++) {
        float* a=w+t*37;const float* h=human+t*78;
        R inv=(pelvis(a)*Z(a[19]*deg)).transpose();
        const R goal=inv*rotation(h,2)*axes;
        const double bias=2*atan2(.130526,.991445);
        V head=zyx(goal);
        // If ZYX coordinates are infeasible, minimize rotation distance over the free
        // axes. Each 1D minimizer is the twist of the remaining rotation about that axis.
        if(std::abs(head[0])>90*deg || std::abs(head[1]-bias)>25*deg || std::abs(head[2])>26*deg) {
            head[0]=std::clamp(head[0],-90*deg,90*deg);
            head[1]=std::clamp(head[1],bias-25*deg,bias+25*deg);
            head[2]=std::clamp(head[2],-26*deg,26*deg);
            for(int k=0;k<3;k++) {
                R t=goal*X(-head[2])*Y(-head[1]);
                head[0]=std::clamp(atan2(t(1,0)-t(0,1),t(0,0)+t(1,1)),-90*deg,90*deg);
                t=Y(-head[1])*Z(-head[0])*goal;
                head[2]=std::clamp(atan2(t(2,1)-t(1,2),t(1,1)+t(2,2)),-26*deg,26*deg);
                t=Z(-head[0])*goal*X(-head[2]);
                head[1]=std::clamp(atan2(t(0,2)-t(2,0),t(0,0)+t(2,2)),bias-25*deg,bias+25*deg);
            }
        }
        head/=deg;
        // Preserve variation near stops. For extreme inputs use more of the remaining
        // joint range, retaining a small margin to the physical travel ends.
        V raw=zyx(goal)/deg;
        auto compress=[](double bounded,double request,double onset,double limit) {
            double x=std::abs(bounded)-onset;
            if(x<=0)return bounded;
            if(std::abs(bounded)>=limit && bounded*request>0)x=std::max(x,std::abs(request)-onset);
            double span=limit-onset;
            return std::copysign(onset+span*std::tanh(x/span),bounded);
        };
        a[20]=compress(head[0],raw[0],81.,89.8);
        a[21]=compress(head[1]-bias/deg,raw[1]-bias/deg,14.,24.8);
        a[22]=compress(head[2],raw[2],20.,25.8);
        for(int s=0;s<2;s++) {
            const Arm& arm=arms[s];Target g=arm.target(h,inv,s);
            Q q;
            double best=1e20;
            if(t) {
                q=prev[s];
                Q lower=(q-1.7*arm.step).cwiseMax(arm.lo),upper=(q+1.7*arm.step).cwiseMin(arm.hi);
                best=arm.iterate(q,g,lower,upper,iters);
            }
            // Recover from a wrong IK branch only if the residual outweighs the cost of switching.
            // Output is always rate-limited over the complete clip, including branch transitions.
            if(!t || (t%8==0 && best>.032)) {
                for(int k=0;k<4;k++) {
                    Q other=k==0 ? arm.initial(g) : arm.rest;
                    if(k==2){other[0]=-.55;other[2]=-arm.sign*1.45;other[3]=-1.55;}
                    if(k==3)other[1]=arm.sign*1.85;
                    double score=arm.iterate(other,g,arm.lo,arm.hi,t ? 10 : 16);
                    if(t)score+=.006+.0012*(other-prev[s]).squaredNorm();
                    if(score<best){q=other;best=score;}
                }
            }
            prev[s]=q;
            for(int k=0;k<7;k++)a[23+s*7+k]=float(q[k]/deg);
        }
    }
    for(int c=20;c<23;c++)filter(w,n,c,432,hz);
    for(int c=23;c<37;c++)filter(w,n,c,arms[0].step[(c-23)%7]*hz/deg,hz);
    // Smoothing and rate limits can cut through the torso between two valid IK branches.
    // Find the smallest joint displacement restoring clearance and smooth that transition.
    if(avoid>0)for(int s=0;s<2;s++) {
        const Arm& arm=arms[s];
        for(int pass=0;pass<3;pass++) {
            double worst=0;
            for(int t=0;t<n;t++) {
                float* a=w+t*37+23+s*7;
                Q q=Eigen::Map<Eigen::Matrix<float,7,1>>(a).cast<double>()*deg;
                for(int k=0;k<5;k++) {
                    H gram=H::Identity()*.055; Q rhs=Q::Zero();
                    double cost=arm.clearance(Pose(q,arm.tilt),gram,rhs);
                    worst=std::max(worst,cost);
                    if(cost<1e-6)break;
                    Q delta=gram.llt().solve(rhs);
                    q=(q+delta/std::max(1.,delta.cwiseAbs().maxCoeff()/.16)).cwiseMax(arm.lo).cwiseMin(arm.hi);
                    for(int j=0;j<7;j++)a[j]=float(q[j]/deg);
                }
            }
            if(worst<1e-6)break;
            for(int c=0;c<7;c++)filter(w,n,23+7*s+c,arm.step[c]*hz/deg,hz);
            if(worst<.001)break;
        }
    }
}
} // namespace

extern "C" void walker_upper_ik(float* rows,const float* human,const int64_t* offsets,int count,
    const double* palm,double hz,double avoidance,double orientation,int iterations,int threads) {
    #pragma omp parallel for num_threads(threads) schedule(dynamic,2)
    for(int i=0;i<count;i++) {
        int64_t start=offsets[i];
        solve(rows+37*start,human+78*start,int(offsets[i+1]-start),palm,hz,avoidance,orientation,iterations);
    }
}
