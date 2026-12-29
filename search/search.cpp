// Discrete coordinate descent. Compare all printable one-byte substitutions
// using a clipped multiclass margin loss. An additive class-independent
// score cancels, so there is no intercept or scale to store.
#include <algorithm>
#include <cmath>
#include <random>
using namespace std;
constexpr int D=57,N=96;
extern "C" void sweep(const float *x, const int* labels, int len, const float *dict,
                      int* curr, unsigned seed, float margin,float cap){
    int order[D];
    for (int j=0;j<D;j++) order[j]=j;
    mt19937 gen(seed);
    shuffle(order,order+D,gen);
    float *score=new float[len*10]();
    for(int i=0;i<len;i++)for(int j=0;j<D;j++)for(int k=0;k<10;k++)
        score[i*10+k]+=x[i*D+j]*dict[k*N+curr[j]];
    for(int j:order){
        int idx=curr[j];
        float loss[N]={};
        for(int i=0;i<len;i++){
            float base[10], v=x[i*D+j];
            int y=labels[i];
            float top=1e10f;
            for(int k=0;k<10;k++){
                base[k]=score[i*10+k]-v*dict[k*N+idx];
                if(k!=y) top=min(top,base[k]);
            }
            float bound=2.00001f*abs(v);
            if(top-base[y]>margin+bound||top-base[y]<margin-cap-bound)continue;
            float lo[N];
            for(int a=0;a<N;a++)lo[a]=1e10f;
            for(int k=0;k<10;k++){
                if(k==y||base[k]>top+bound)continue;
                for(int a=0;a<N;a++)lo[a]=min(lo[a],base[k]+dict[k*N+a]*v);
            }
            for(int a=0;a<N;a++){
                float err=margin+base[y]+dict[y*N+a]*v-lo[a];
                loss[a]+=min(cap,max(0.f,err));
            }
        }
        int best=idx;
        for(int a=0;a<93;a++)if(loss[a]+0.000001f<loss[best])best=a;
        if(best!=idx){
            for(int i=0;i<len;i++)for(int k=0;k<10;k++)
                score[i*10+k]+=x[i*D+j]*(dict[k*N+best]-dict[k*N+idx]);
            curr[j]=best;
        }
    }
    delete[] score;
}
