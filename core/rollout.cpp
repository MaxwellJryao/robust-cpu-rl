// Exact v5 simulator steps for three Gymnasium tasks. No fast-math.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
extern "C" int episode(mjModel* m,mjData* d,int task,int skip,int maxn,
        const double* W,const double* mean,const double* scale,
        double* states,double* actions,double* rewards){
    const int start=task==2?2:1, dim=m->nq+m->nv-start;
    const double cost=task==0?0.1:(task==1?0.001:0.0001);
    for(int t=0;t<maxn;t++){
        double* obs=states+dim*t;
        int k=0;
        for(int i=start;i<m->nq;i++)obs[k++]=d->qpos[i];
        for(int i=0;i<m->nv;i++)obs[k++]=task==1?std::clamp(d->qvel[i],-10.,10.):d->qvel[i];
        double square=0.;
        for(int i=0;i<m->nu;i++){
            double a=0.;
            for(int j=0;j<dim;j++)a+=W[i*dim+j]*((obs[j]-mean[j])/scale[j]);
            double v=std::clamp(a,-1.,1.);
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

// Vectorized step for SB3. Float32 actions match the reference PPO path.
extern "C" void batch(mjModel** ms,mjData** ds,int n,int task,int skip,const float *actions,
                      double* obs,float* rews,int* counts){
    const int start=task==2?2:1;
    const float cost=task==0?0.1f:(task==1?0.001f:0.0001f);
    for(int i=0;i<n;i++){
        auto m=ms[i];auto d=ds[i];
        float sq=0;
        for(int j=0;j<m->nu;j++){
            float a=*actions++;
            d->ctrl[j]=a;
            sq+=a*a;
        }
        double x=d->qpos[0];
        for(int j=0;j<skip;j++)mj_step(m,d);
        mj_rnePostConstraint(m,d);
        bool ok=true;
        if(task==1){
            ok=d->qpos[1]>.7 && std::abs(d->qpos[2])<.2;
            for(int j=2;j<m->nq;j++)ok&=std::abs(d->qpos[j])<100.;
            for(int j=0;j<m->nv;j++)ok&=std::abs(d->qvel[j])<100.;
        }
        rews[i]=(d->qpos[0]-x)/(m->opt.timestep*skip)+(task==1&&ok?1.:0.)-cost*sq;
        for(int j=start;j<m->nq;j++)*obs++=d->qpos[j];
        for(int j=0;j<m->nv;j++)*obs++=task==1?std::clamp(d->qvel[j],-10.,10.):d->qvel[j];
        counts[i]=ok?counts[i]+1:-1;
    }
}
