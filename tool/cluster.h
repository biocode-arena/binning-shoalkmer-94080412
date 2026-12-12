// Depth is represented in square-root coordinates. Resolve deviations
// parallel and transverse to the abundance profile separately.
struct Residual {
    float radial,shape,tnf;
    float chi() const {return radial+shape;}
};
inline float uncertainty(float len){
    return 1.f/max(len-180,500.f);
}
inline float distance2(const Cov &a,const Cov &b) {
    float d=0;
    #pragma omp simd reduction(+:d)
    for(int j=0;j<ns;j++)d+=sq(a[j]-b[j]);
    return d;
}
struct Depth {
    float len=0, amp=0, err=0;
    Cov d{};
    void update() {
        amp=sqrtf(distance2(d,Cov{}));
        err=uncertainty(len);
    }
};
struct Model: Depth {
    Tetra f{};
    float typical=0;
    int pieces=0;
    int id=-1;
    mutable shared_ptr<context::Bag> bag;
    void collect(context::Bag& dest) const {
        if(bag)dest.add(*bag);
        else if(id>=0){dest.add(context::counts[id],ct[id].x.unit,ct[id].x.len);dest.ids.push_back(id);}
    }
    const context::Pattern& pattern()const{
        if(!bag){
            auto b=make_shared<context::Bag>();
            collect(*b);
            bag=move(b);
        }
        return bag->get();
    }
    Model()=default;
    Model(const Feature& c): f(c.f) {id=c.id; len=typical=c.len; pieces=1; d=c.d;update();}
    void absorb(const Model& c){
        if(!bag){
            auto b=make_shared<context::Bag>();
            collect(*b);
            bag=move(b);
        }
        c.collect(*bag);
        float r=c.len/max(1.f,len+c.len);
        for(int k=0;k<ns;k++)d[k]+=(c.d[k]-d[k])*r;
        for(int k=0;k<K;k++)f[k]+=(c.f[k]-f[k])*r;
        typical+=(c.typical-typical)*r;
        len+=c.len;
        pieces+=c.pieces;
        update();
    }
};

inline Residual residual(const Model& a,const Model& b,float limit,float extra=0){
    float q=a.err+b.err+extra;
    float power=sq(a.amp+b.amp)*.25f;
    float v=84*q+.000085f+.000006f*power/ns;
    float r2=sq(a.amp-b.amp);
    float radial=r2/(v+.00006f+.000023f*power);
    if(radial>limit)return {radial,0,1e8f};
    float shape=ns==1?0.f:max(0.f,distance2(a.d,b.d)-r2)/v;
    if(radial+shape>limit)return {radial,shape,1e8f};
    float tnf=delta(a.f,b.f)/((a.err+b.err+min(.000081f,.75f*extra)+.0000055f)*signature_scale);
    return {radial,shape,tnf};
}

// A split selected from a continuous cloud will generally have many
// intermediate observations. Check variation along the line joining the
// centers before pooling two mature clusters.
struct Width {
    float composition,depth;
};
Width spread(const Model& a,const Model& b){
    Tetra df;
    Cov dd;
    float F=delta(a.f,b.f),D=distance2(a.d,b.d);
    for(int k=0;k<K;k++)df[k]=(a.f[k]-b.f[k])/max(1.e-15f,F);
    for(int k=0;k<ns;k++)dd[k]=(a.d[k]-b.d[k])/max(1.e-15f,D);
    auto calc=[&](const Model& m){
        float t=0,d=0,w=0;
        size_t count=m.bag->ids.size(), take=min<size_t>(200,count);
        for(size_t i=0;i<take;i++){
            int j=m.bag->ids[i*count/take];
            auto &x=ct[j].x;
            float s=0,p=0;
            #pragma omp simd reduction(+:s)
            for(int k=0;k<K;k++)s+=(x.f[k]-m.f[k])*df[k];
            for(int k=0;k<ns;k++)p+=(x.d[k]-m.d[k])*dd[k];
            t+=min(.64f,s*s)*x.len;
            d+=min(.64f,p*p)*x.len;
            w+=x.len;
        }
        return Width{t/max(1.f,w),d/max(1.f,w)};
    };
    auto x=calc(a),y=calc(b);
    return {sqrtf(.5f*(x.composition+y.composition)),D>1e-9f?sqrtf(.5f*(x.depth+y.depth)):1.f};
}

// Cache an inexpensive necessary condition for a candidate match.
// Dropping coordinates bounds squared depth distance from below.
// The radial noise variance bounds both variances from above, and
// (a+b)^2/4 <= (a^2+b^2)/2 separates it into two cacheable terms.
struct Probe {
    float x,y,z,variance;
    explicit Probe(const Model& m,bool pooling=false) :
        x(m.d[0]),y(m.d[1]),z(m.d[2]) {
        float err=m.err;
        if(pooling)err+=.205f*max(0.f,uncertainty(m.typical)-m.err);
        variance=84*err+.000073f+(.000012f+.000003f/ns)*sq(m.amp);
    }
    bool accepts(const Probe &p,float limit)const{
        return sq(x-p.x)+sq(y-p.y)+sq(z-p.z)<=limit*(variance+p.variance);
    }
};

struct GroupMatch {
    float key=1e10;
    int group=-1;
};

// The first pass is deliberately stringent. A later pass compares the
// pooled signatures, so an unusual seed needn't permanently split a bin.
inline float join_cost(const Model& x,const Model& b,int pass){
    float dep=(pass==0?6.f:11.f)+ns*(pass==0?2.1f:2.8f);
    float size=min(x.len,b.len);
    float bulk=min(size*.000002f,1.f);
    if(pass>0)dep*=1-.23f*bulk;
    // Once two sets have formed by selection in feature space, their
    // means are biased apart. Allow a fraction of member-level noise,
    // using the bp-weighted mean length to discount tiny satellites.
    float extra=0;
    if(pass>0){
        float qa=max(0.f,uncertainty(x.typical)-x.err);
        float qb=max(0.f,uncertainty(b.typical)-b.err);
        extra=min(.00021f,.205f*(qa+qb));
    }
    auto u=residual(x,b,dep,extra);
    if(u.chi()>dep)return 1e10;
    float avail=1-u.chi()/dep;
    float cap=(pass==0?1.56f:2.3f)+.20f*(ns-1);
    if(pass>0)cap+=.9f*(1-bulk);
    if(pass>0)cap+=1.35f*min(1.f,bulk*3)*min(1.f,4.f/min(x.pieces,b.pieces));
    cap*=.56f+.54f*avail;
    // For very tight differential profiles allow a wider spread of
    // genomic composition, especially on large chromosomes.
    if(ns>=3 && pass>0){
        float t=min(1.f,size/85000.f);
        float distinct=(x.err+b.err+.000004f)/(x.err+b.err+.000004f+extra);
        cap+=t*(ns-2)*9.f*distinct*sq(max(0.f,1.f-u.chi()/(2.f*ns)));
    }
    float corroboration=0;
    if(pass>0 && size>=85000 && u.tnf<=3*cap){
        float agree=x.pattern().agreement(b.pattern());
        corroboration=max(-2.f,agree);
        float support=min(x.len/x.typical,b.len/b.typical);
        float trust=min(1.f,size/570000.f);
        if(support>=8 && size>=160000){
            auto width=spread(x,b);
            // In particular, avoid merging distinct depth modes even
            // when the sequence signatures of two strains nearly coincide.
            if(width.depth<.235f && u.chi()>1.45f)return 1e10;
            if(width.composition<.235f && agree<.65f && (ns<3 || u.chi()>ns))
                cap*=.43f;
            if(width.composition>.28f && width.depth>.3f && size<450000)
                trust*=.35f;
        }
        if(agree>0)cap*=1+min(1.6f,.78f*agree);
        if(agree<0 && (ns<=2 || u.chi()>ns))
            cap*=1/(1+trust*min(3.f,-.74f*agree));
        if(size>650000 && ns==1 && agree<0 && support>=12)cap*=.55f;
    }
    if(u.tnf>cap)return 1e10;
    return u.chi()+9.f*u.tnf + min(3.f,x.len/max(1.f,b.len))-corroboration;
}

using Groups=vector<Model>;
void pool(Groups &bins){
    sort(bins.begin(),bins.end(),[](const Model &a,const Model &b){return a.len>b.len;});
    vector<Probe> keys;
    keys.reserve(bins.size());
    size_t used=0;
    for(size_t j=0;j<bins.size();j++){
        auto &m=bins[j];
        Probe test(m,true);
        GroupMatch best;
        for(size_t i=0;i<used;i++){
            if(!test.accepts(keys[i],11.f+2.8f*ns))continue;
            float v=join_cost(m,bins[i],1);
            if(v<best.key)best={v,int(i)};
        }
        if(best.group<0){
            keys.push_back(test);
            bins[used++]=m;
        }else{
            bins[best.group].absorb(m);
            keys[best.group]=Probe(bins[best.group],true);
        }
    }
    bins.resize(used);
}

void filter_size(Groups &a,float cut){
    float peak=0;
    for(auto &x:a)peak=max(peak,x.len);
    a.erase(remove_if(a.begin(),a.end(),[=](auto &x){return x.len<min(peak,cut);}),a.end());
}

// One-dimensional index on abundance for construction of seed groups.
// The bound includes both groups' depth uncertainty since input is
// processed longest first. Subsequent exact tests use every sample.
class Index {
    static constexpr int buckets=2048;
    struct Cell { Probe p; int id; };
    vector<vector<Cell>> slot=vector<vector<Cell>>(buckets);
    static int id(float a){return int(min(float(buckets-1),a*4));}
public:
    void reset(const Groups& groups){
        for(auto &v:slot)v.clear();
        for(size_t i=0;i<groups.size();i++)slot[id(groups[i].amp)].push_back({Probe(groups[i]),int(i)});
    }
    void insert(Groups &a,const Model& x){
        Probe test(x);
        float limit=6.f+2.1f*ns;
        float radius=1.04f*sqrtf(limit*(168*x.err+.00015f+.00003f*sq(x.amp)));
        int l=id(max(0.f,x.amp-radius)),r=id(x.amp+radius);
        int at=0,idx=0;
        GroupMatch best;
        for(int i=l;i<=r;i++) {
            auto &s=slot[i];
            for(int j=0;j<int(s.size());j++){
                if(!test.accepts(s[j].p,limit))continue;
                int z=s[j].id;
                float k=join_cost(x,a[z],0);
                if(k<best.key){best={k,z};at=i;idx=j;}
            }
        }
        if(best.group<0){
            slot[id(x.amp)].push_back({test,int(a.size())});
            a.push_back(x);
        }else{
            auto &b=a[best.group];
            b.absorb(x);
            int now=id(b.amp);
            if(now!=at){
                slot[at][idx]=slot[at].back();
                slot[at].pop_back();
                slot[now].push_back({Probe(b),best.group});
            }else slot[at][idx].p=Probe(b);
        }
    }
};

Groups seed(const vector<int>& order,double bases){
    Groups seeds;
    Index index;
    size_t i=0;
    // Reconsider orphan groups between length bands. Limit their number
    // on heavily fragmented assemblies.
    size_t budget=1800+size_t(bases/430000.);
    float smallest=min(ct[order[min(order.size()-1,order.size()/8)]].x.len,3500.f);
    smallest=max(min(1500.f,ct[order[0]].x.len),smallest*.92f);
    for(float cut:{18000.f,7500.f,smallest}){
        index.reset(seeds);
        size_t start=i;
        while(i<order.size() && ct[order[i]].x.len>=cut){
            index.insert(seeds,Model(ct[order[i++]].x));
            if(seeds.size()>budget){
                size_t keep=budget*2/3;
                nth_element(seeds.begin(),seeds.begin()+keep,seeds.end(),
                    [](const Model&a,const Model&b){return a.len>b.len;});
                seeds.resize(keep);
                index.reset(seeds);
            }
        }
        if(i>start){
            if(verbose)cerr<<"at "<<i<<" (min "<<cut<<") "<<seeds.size()<<" groups";
            pool(seeds);
            if(verbose)cerr<<" -> "<<seeds.size()<<'\n';
        }
    }
    filter_size(seeds,125000.f);
    pool(seeds);
    return seeds;
}

struct Call {
    int bin=-1;
    float score=1.e8, gap=0;
    Residual u{};
    bool plausible=false;
};
inline float assignment_cost(const Residual& z,const Model& b,const Model& x){
    float profile=(8.f+ns)*log1pf(z.shape/(12.f+ns));
    float radial=6.f*log1pf(z.radial/9);
    float comp=(ns==1?20.f:14.f)*log1pf(z.tnf*1.3f);
    float prior=min(1.f,b.len/900000.f);
    // A small prototype has a wide predictive distribution. Penalize
    // that width so it cannot win simply by having high uncertainty.
    float width=log1pf(b.err/(x.err+.0000055f));
    return profile+radial+comp+5.f*width-1.4f*prior;
}
inline bool plausible(const Residual& u){
    if(u.chi()>38+6*ns || u.tnf>16)return false;
    if(ns>=3 && u.chi()<5+2*ns)return true;
    return u.tnf<5.8f || (u.tnf<12 && u.chi()<5+ns);
}
// Compare a short list using departures from the expected five-mer
// counts. This is only useful in close races. The cap keeps a weak
// higher-order signature from overriding the primary evidence.
vector<Probe> prepare(const Groups& bins){
    vector<Probe> keys;
    keys.reserve(bins.size());
    for(auto &b:bins){
        if(ns<=2)b.pattern();
        keys.emplace_back(b);
    }
    return keys;
}
Call choose(const Model &x,const Groups& bins,const vector<Probe>& keys) {
    Call hits[4];
    Probe test(x);
    for(int j=0;j<(int)bins.size();j++){
        if(!test.accepts(keys[j],42+6*ns))continue;
        const Model& b=bins[j];
        auto u=residual(x,b,42+6*ns);
        if(u.tnf>18)continue;
        float cost=assignment_cost(u,b,x);
        if(cost>=hits[3].score)continue;
        int k=3;
        while(k>0 && cost<hits[k-1].score){
            hits[k]=hits[k-1];
            --k;
        }
        hits[k]={j,cost,0,u,plausible(u)};
    }
    float gap=hits[1].score-hits[0].score;
    if(ns<=2 && gap<8 && hits[1].bin>=0){
        context::Five hist;
        auto &c=context::counts[x.id];
        for(int i=0;i<512;i++)hist[i]=c[i]*ct[x.id].x.unit;
        context::Pattern z;
        z.compute(hist,x.len);
        float normwt=x.len/(x.len+300);
        auto evidence=[&](int bin){
            auto &t=bins[bin].bag->p;
            return normwt*(t.norm-270.f*t.noise)-2*z.dot(t);
        };
        float base=evidence(hits[0].bin);
        float best=hits[0].score, next=1e8;
        int win=0;
        for(int i=1;i<4 && hits[i].bin>=0;i++){
            float change=(evidence(hits[i].bin)-base)*min(x.len,36000.f)/12.f;
            float cost=hits[i].score+clamp(change,-6.f,6.f);
            if(cost<best){next=best;best=cost;win=i;}
            else next=min(next,cost);
        }
        hits[win].gap=next-best;
        return hits[win];
    }
    hits[0].gap=gap;
    return hits[0];
}
void refit(Groups& groups,const vector<int>& order,float min_len){
    int n=0;
    while(n<(int)order.size() && ct[order[n]].x.len>=min_len)n++;
    if(n<int(ct.size())/8)while(n<(int)order.size() && ct[order[n]].x.len>=1600)n++;
    if(!n)return;
    auto keys=prepare(groups);
    vector<Call> calls(n);
    #pragma omp parallel for schedule(dynamic,64) if(n*groups.size()>16000)
    for(int i=0;i<n;i++)calls[i]=choose(Model(ct[order[i]].x),groups,keys);
    Groups revised(groups.size());
    for(int i=0;i<n;i++){
        auto &c=calls[i];
        if(!c.plausible || c.gap<.5)continue;
        Model x(ct[order[i]].x);
        // A poorly fitting contig has less influence on the next center.
        float shrink=max({1.f,c.u.chi()/(ns*2+3.f),c.u.tnf*.47f});
        x.len/=shrink;
        revised[c.bin].absorb(x);
    }
    for(size_t j=0;j<groups.size();j++)if(revised[j].len<20000)revised[j]=groups[j];
    filter_size(revised,115000);
    pool(revised);
    groups.swap(revised);
}
void summarize(const Groups &groups){
    if(!verbose)return;
    cerr<<groups.size()<<" centers\n";
    for(int k=0;k<min(24,int(groups.size()));k++){
        auto &x=groups[k];
        cerr<<k+1<<" "<<int(x.len)<<" pieces "<<x.pieces;
        for(int a=0;a<ns;a++)cerr<<" "<<sq(x.d[a]);
        cerr<<'\n';
    }
}

vector<Call> classify(const Groups& groups){
    auto keys=prepare(groups);
    vector<Call> calls(ct.size());
    #pragma omp parallel for schedule(dynamic,64) if(ct.size()*groups.size()>16000)
    for(int i=0;i<int(ct.size());i++){
        auto &c=calls[i];
        c=choose(Model(ct[i].x),groups,keys);
        if(c.plausible && (c.gap>.8f || ct[i].x.len>=5000))ct[i].label=c.bin;
    }
    return calls;
}
