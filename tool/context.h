// Higher order composition check. Within each central triplet, fit
// independent left and right flanks. Keep the departures from this null
// model, which carry information beyond the four-mer margins.
namespace context {
using Counts=array<uint16_t,512>;
using Five=array<float,512>;
int lut[1024],rev[1024],left[512],right[512];
void init(){
    int j=0;
    for(int i=0;i<1024;i++){
        int r=0;
        for(int h=0;h<10;h+=2)r=r*4+3-((i>>h)&3);
        rev[i]=r;
        if(i<r){left[j]=i;right[j]=r;}
        lut[i]=i<r?j++:lut[r];
    }
}
struct Pattern {
    Five z{};
    float norm=0, noise=0;
    void compute(const Five& hist,float len) {
        // hist stores pooled strand counts. Each five-mer has exactly
        // one distinct reverse complement. Keep just one of each pair.
        float scale=1/sqrtf(max(1.f,len));
        for(int m=0;m<256;m+=4){
            float x[4][4],l[4]{},r[4]{};
            for(int i=0;i<4;i++)for(int j=0;j<4;j++){
                float a=hist[lut[m+256*i+j]]+.24f;
                x[i][j]=a;
                l[i]+=a;
                r[j]+=a;
            }
            float q=1/(l[0]+l[1]+l[2]+l[3]);
            for(int i=0;i<4;i++)for(int j=0;j<4;j++){
                int k=m+256*i+j;
                if(k>rev[k])continue;
                float e=l[i]*r[j]*q;
                z[lut[k]]=(x[i][j]-e)*scale/sqrtf(e);
            }
        }
        norm=inner_product(z.begin(),z.end(),z.begin(),0.f);
        noise=1.f/max(1.f,len);
    }
    float dot(const Pattern& other)const{
        float s=0;
        #pragma omp simd reduction(+:s)
        for(int i=0;i<512;i++)s+=z[i]*other.z[i];
        return s;
    }
    // Signed evidence for a common direction, with a finite-count
    // correction for the 64 strand-paired 4x4 contingency tables.
    float agreement(const Pattern& other)const{
        float n=noise,m=other.noise;
        float a=max(.0004f,norm-315*n),b=max(.0004f,other.norm-315*m);
        float var=a*m+b*n+360*m*n+175*(n*n*b/a+m*m*a/b);
        return (dot(other)-.90f*sqrtf(a*b))/sqrtf(2*var+.0016f*a*b);
    }
};
struct Bag {
    vector<int> ids;
    Five counts{};
    Pattern p;
    float length=0;
    bool fresh=false;
    void add(const Counts& freq,float unit,float len){
        for(int i=0;i<512;i++)counts[i]+=unit*freq[i];
        length+=len;
        fresh=false;
    }
    void add(const Bag& other){
        ids.insert(ids.end(),other.ids.begin(),other.ids.end());
        for(int i=0;i<512;i++)counts[i]+=other.counts[i];
        length+=other.length;
        fresh=false;
    }
    const Pattern& get(){
        if(!fresh){p.compute(counts,length);fresh=true;}
        return p;
    }
};
unique_ptr<Counts[]> counts;
}
