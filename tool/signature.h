// Learn a metric on reverse-complement pooled four-mer profiles.  Each
// training example consists of two adjacent pieces of ONE input contig.
namespace signature {
using Row = array<double,K>;
using Matrix = array<Row,K>;
struct Example { Tetra diff, mean; };

struct Encoder {
    int code[256],lut[256];
    Encoder() {
        fill_n(code,256,-1);
        for(int i=0;i<4;i++)code[int("ACGT"[i])]=code[int("acgt"[i])]=i;
        int cnt=0;
        for(int v=0;v<256;v++) {
            int rv=0;
            for(int h=0;h<8;h+=2)rv=rv*4+3-((v>>h)&3);
            lut[v]=v<=rv?cnt++:lut[rv];
        }
    }
    using Hist=array<int,1024>;
    void count(string_view seq,Hist& bins, int &n,int &v,int &run) const {
        for(unsigned char b:seq){
            int a=code[b];
            if(a<0){
                if(b>32){n++;run=0;}
                continue;
            }
            v=((v<<2)|a)&1023;
            if(++run>=5) bins[v]++;
            ++n;
        }
    }
    void profile(const Hist& bins,Tetra& f) const {
        f.fill(0);
        int n=0;
        for(int i=0;i<256;i++){
            // Average the prefix and suffix margins, preserving strand
            // symmetry even at contig ends and ambiguous bases.
            int a=bins[4*i]+bins[4*i+1]+bins[4*i+2]+bins[4*i+3];
            int b=bins[i]+bins[i+256]+bins[i+512]+bins[i+768];
            f[lut[i]]+=a+b;
            n+=a;
        }
        float t=1/(n+K*.22f);
        for(float &x:f)x=sqrtf((.5f*x+.22f)*t);
    }
    void extract(Contig& c,Example* data,int num) const {
        int v=0,run=0,n=0;
        Hist total{};
        if(!num)count(c.seq,total,n,v,run);
        for(int i=0;i<num;i++){
            size_t start=c.seq.size()*i/num, end=c.seq.size()*(i+1)/num;
            size_t mid=(start+end)/2;
            // Bound the size of a training pair even for a very long chromosome.
            size_t half=min<size_t>(22000,(end-start)/2);
            count(c.seq.substr(start,mid-half-start),total,n,v,run);
            Hist a{},b{};
            int n0=n;
            count(c.seq.substr(mid-half,half),a,n,v,run);
            int n1=n;
            count(c.seq.substr(mid,half),b,n,v,run);
            float w=sqrtf(float(n1-n0)*(n-n1)/max(1,n-n0));
            profile(a,data[i].diff);
            profile(b,data[i].mean);
            for(int j=0;j<K;j++){
                float p=data[i].diff[j],q=data[i].mean[j];
                data[i].diff[j]=(p-q)*w;
                data[i].mean[j]=(p+q)*.5f;
            }
            for(int j=0;j<1024;j++)total[j]+=a[j]+b[j];
            count(c.seq.substr(mid+half,end-mid-half),total,n,v,run);
        }
        c.x.len=n;
        profile(total,c.x.f);
        int id=c.x.id=int(&c-ct.data());
        auto &d=context::counts[id];
        int top=*max_element(total.begin(),total.end());
        int unit=1+top/32768;
        c.x.unit=unit;
        if(unit==1){
            for(int i=0;i<512;i++)
                d[i]=uint16_t(total[context::left[i]]+total[context::right[i]]);
        }else{
            for(int i=0;i<512;i++)
                d[i]=uint16_t((total[context::left[i]]+total[context::right[i]])/unit);
        }
    }
};

void cholesky(Matrix &m){
    // Lower triangular, with a small rounding safeguard.
    for(int i=0;i<K;i++){
        for(int j=0;j<=i;j++){
            double s=0;
            #pragma omp simd reduction(+:s)
            for(int a=0;a<j;a++)s+=m[i][a]*m[j][a];
            double x=m[i][j]-s;
            m[i][j]=i==j?sqrt(max(1.e-14,x)):x/m[j][j];
        }
        fill(m[i].begin()+i+1,m[i].end(),0.);
    }
}
void invert(Matrix &m){
    cholesky(m);
    Matrix z{};
    for(int i=0;i<K;i++){
        z[i][i]=1;
        for(int j=0;j<i;j++){
            double v=m[i][j];
            #pragma omp simd
            for(int a=0;a<=j;a++)z[i][a]-=v*z[j][a];
        }
        double s=1/m[i][i];
        for(int j=0;j<=i;j++)z[i][j]*=s;
    }
    m={};
    for(int i=0;i<K;i++)for(int j=0;j<=i;j++){
        double v=z[i][j];
        #pragma omp simd
        for(int a=0;a<=j;a++)m[j][a]+=v*z[i][a];
    }
}

struct Projection {
    array<Tetra,K> p;
    void apply(Tetra& x)const {
        Tetra result{};
        for(int j=0;j<K;j++) {
            float s=x[j];
            #pragma omp simd
            for(int k=0;k<=j;k++)result[k]+=p[j][k]*s;
        }
        x=result;
    }
    void train(vector<Example>& train) {
        int n=train.size();
        // Hold out some pairs to normalize squared distances into units
        // of reciprocal effective length.
        int check=min(1300,n/4);
        int fit=n-check;
        signature_scale=1.08f+175.f/(fit+185);
        Row center{};
        Matrix inner{},between{};
        for(int h=0;h<fit;h++)for(int j=0;j<K;j++)center[j]+=train[h].mean[j];
        for(auto &v:center)v/=max(1,fit);
        #pragma omp parallel for schedule(static,2) if(fit>350)
        for(int i=0;i<K;i++){
            for(int h=0;h<fit;h++){
                auto &ex=train[h];
                double d=ex.diff[i], a=ex.mean[i]-center[i];
                #pragma omp simd
                for(int j=0;j<=i;j++){
                    inner[i][j]+=d*ex.diff[j];
                    between[i][j]+=a*(ex.mean[j]-center[j]);
                }
            }
        }
        // All directions get some weight. Directions varying much more
        // across examples than within one retain more of their precision.
        double ridge=.075+60./(fit+120);
        for(int i=0;i<K;i++)for(int j=0;j<=i;j++){
            inner[i][j]=inner[i][j]/max(1,fit)+(i==j?ridge:0);
            between[i][j]=inner[i][j]+5500*between[i][j]/max(1,fit);
        }
        invert(inner);
        invert(between);
        for(int i=0;i<K;i++)for(int j=0;j<=i;j++)
            inner[i][j]-=.935*between[i][j];
        cholesky(inner);
        for(int j=0;j<K;j++)copy_n(inner[j].data(),K,p[j].data());

        vector<float> d;
        for(int i=fit;i<n;i++){
            auto x=train[i].diff;
            apply(x);
            d.push_back(inner_product(x.begin(),x.end(),x.begin(),0.f));
        }
        double scale=0;
        if(!d.empty()){
            sort(d.begin(),d.end());
            for(int i=check/4;i<check-check/4;i++)scale+=d[i];
            scale/=check-2*(check/4);
        }
        if(scale<1.e-4)scale=55*.065/ridge;
        if(verbose)cerr<<"signature pairs "<<fit<<" calibration "<<check<<" scale "<<scale<<'\n';
        float mult=1/sqrt(scale);
        for(auto &row:p)for(float &v:row)v*=mult;
    }
};

void compute(){
    Encoder encoder;
    context::init();
    context::counts.reset(new context::Counts[ct.size()]);
    vector<int> idx(ct.size()+1);
    size_t min_train=8000;
    for(;min_train>2000;min_train/=2){
        int n=0;
        for(auto &c:ct)if(c.seq.size()>=min_train)n+=max<size_t>(1,c.seq.size()/28500);
        if(n>=1000 || n>int(ct.size())/3)break;
    }
    int64_t possible=0;
    for(auto &c:ct)if(c.seq.size()>=min_train)
        possible+=max<size_t>(1,c.seq.size()/28500);
    int need=min<int64_t>(9000,possible);
    int64_t total=0;
    for(size_t j=0;j<ct.size();j++){
        if(ct[j].seq.size()>=min_train)total+=max<size_t>(1,ct[j].seq.size()/28500);
        idx[j+1]=total*need/max<int64_t>(1,possible);
    }
    vector<Example> examples(need);
    #pragma omp parallel for schedule(dynamic,3)
    for(int i=0;i<(int)ct.size();i++)
        encoder.extract(ct[i],idx[i]<need?&examples[idx[i]]:nullptr,idx[i+1]-idx[i]);
    // Keep large local changes from dominating the noise covariance.
    for(auto &e:examples){
        float norm=inner_product(e.diff.begin(),e.diff.end(),e.diff.begin(),0.f);
        if(norm>135){
            float v=sqrtf(135/norm);
            for(float &p:e.diff)p*=v;
        }
    }
    // Spread the validation pieces over the whole input, even if sorted.
    uint32_t state=12345;
    for(int i=need-1;i>0;i--){
        state=1664525*state+1013904223;
        swap(examples[i],examples[state%(i+1)]);
    }
    Projection transform;
    transform.train(examples);
    #pragma omp parallel for schedule(static) if(ct.size()>1000)
    for(int i=0;i<(int)ct.size();i++)transform.apply(ct[i].x.f);
}
} // namespace signature
