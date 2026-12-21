// Periodic control training. Use the same v5 transitions as ../rollout.cpp.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
extern "C" int control(mjModel* m,mjData* d,int task,int skip,int maxn,
        const double* target,double kp,double kd,double* actions,double* rewards){
    const double cost=task==0?0.1:(task==1?0.001:0.0001);
    for(int t=0;t<maxn;t++){
        double square=0.;
        for(int i=0;i<m->nu;i++){
            double v=target[t*m->nu+i];
            if(kp>0.) {
                double speed=d->qvel[m->nv-m->nu+i];
                if(task==1) speed=std::clamp(speed,-10.,10.);
                v=kp*(v-d->qpos[m->nq-m->nu+i])-kd*speed;
            }
            v=std::clamp(v,-1.,1.);
            actions[t*m->nu+i]=d->ctrl[i]=v;
            square+=v*v;
        }
        double x=d->qpos[0];
        for(int f=0;f<skip;f++)mj_step(m,d);
        mj_rnePostConstraint(m,d);
        bool ok=true;
        if(task==1){
            ok=d->qpos[1]>.7 && std::abs(d->qpos[2])<.2;
            for(int j=2;j<m->nq;j++)ok&=std::abs(d->qpos[j])<100.;
            for(int j=0;j<m->nv;j++)ok&=std::abs(d->qvel[j])<100.;
        }
        rewards[t]=(d->qpos[0]-x)/(m->opt.timestep*skip)+(task==1&&ok?1.:0.)-cost*square;
        if(!ok)return t+1;
    }
    return maxn;
}
