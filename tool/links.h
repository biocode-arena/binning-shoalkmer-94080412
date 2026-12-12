// Infer a common assembly overlap directly from terminal sequence.  Two
// contig ends looking into alternative branches share a prefix up to the
// branch point. A contig entering the same branch has the opposite sense.
namespace links {
constexpr int max_overlap=255;
const array<unsigned char,256> dna=[](){
    array<unsigned char,256> code;
    code.fill(4);
    for(int i=0;i<4;i++)code[int("ACGT"[i])]=code[int("acgt"[i])]=i;
    return code;
}();
struct Tip {
    unsigned char base[max_overlap];
    int size=0;
    explicit Tip(int id, int limit=max_overlap) {
        string_view s=ct[id/2].seq;
        bool right=id%2;
        unsigned char mask=right?3:0;
        int stride=right?-1:1;
        if(s.empty())return;
        auto p=s.data()+(right?s.size()-1:0);
        for(size_t i=0;i<s.size() && size<limit;i++){
            unsigned char c=p[ptrdiff_t(i)*stride];
            if(c<=32)continue;
            unsigned char a=dna[c];
            if(a==4)return;
            base[size++]=a^mask;
        }
    }
    uint64_t hash(int n)const{
        uint64_t h=0;
        for(int i=0;i<n;i++)h=h*5+base[i]+1;
        return h;
    }
    uint64_t reverse(int n)const{
        uint64_t h=0;
        for(int i=n-1;i>=0;i--)h=h*5+4-base[i];
        return h;
    }
};
struct End {
    uint64_t key;
    int id; bool sense;
    bool operator<(const End& other)const{
        return key==other.key?id<other.id:key<other.key;
    }
};
int mode(){
    vector<End> sketch;
    int n=2*ct.size(),take=min(n,55000);
    sketch.reserve(take);
    for(int i=0;i<take;i++){
        int id=int64_t(n)*i/take;
        Tip t(id,25);
        if(t.size>=25)sketch.push_back({t.hash(25),id,false});
    }
    sort(sketch.begin(),sketch.end());
    array<int,max_overlap+1> hist{};
    for(size_t i=1;i<sketch.size();i++)if(sketch[i-1].key==sketch[i].key) {
        Tip a(sketch[i-1].id), b(sketch[i].id);
        int k=0;
        while(k<min(a.size,b.size) && a.base[k]==b.base[k])k++;
        if(k>=31)hist[k]++;
    }
    int peak=max_element(hist.begin(),hist.end())-hist.begin();
    if(verbose)cerr<<"overlap peak "<<peak<<" frequency "<<hist[peak]<<'\n';
    return hist[peak]>=2?peak:0;
}
struct Link {
    int tip,other;
    bool direct;
};
struct Network {
    vector<Link> edges;
    int k=0;
    void build(){
        k=mode();
        if(!k)return;
        vector<End> ends(2*ct.size());
        #pragma omp parallel for schedule(static) if(ends.size()>3000)
        for(int i=0;i<(int)ends.size();i++){
            Tip t(i,k);
            if(t.size<k || ct[i/2].x.len<2*k)continue;
            uint64_t a=t.hash(k),b=t.reverse(k);
            ends[i]={min(a,b),i,a<b};
        }
        sort(ends.begin(),ends.end());
        for(size_t i=0,j;i<ends.size();i=j){
            j=i+1;
            while(j<ends.size() && ends[j].key==ends[i].key)j++;
            if(!ends[i].key || j-i>6)continue;
            for(size_t a=i;a<j;a++)for(size_t b=i;b<j;b++){
                if(ends[a].id/2!=ends[b].id/2)
                    edges.push_back({ends[a].id,ends[b].id/2,ends[a].sense!=ends[b].sense});
            }
        }
        sort(edges.begin(),edges.end(),[](auto a,auto b){return a.tip<b.tip;});
        if(verbose)cerr<<edges.size()/2<<" end matches\n";
    }
    struct Vote {
        int bin=-1,hits=0,through=0;
        float support=0;
    };
    int consider(size_t lo,size_t hi,const Groups& bins,
                 const vector<Call>& calls,const vector<int>& labels)const {
        int i=edges[lo].tip/2, old=labels[i];
        auto &call=calls[i];
        auto &c=ct[i];
        if(c.x.len>100000 && old>=0)return old;
        Vote votes[10];
        int n=0;
        float total=0;
        for(size_t t=lo;t<hi;t++){
            auto &e=edges[t];
            int j=e.other,bin=labels[j];
            if(bin<0)continue;
            bool twice=false;
            if(!e.direct)for(size_t p=t+1;p<hi;p++)if(edges[p].other==j)twice=true;
            for(size_t p=lo;p<t;p++)if(edges[p].other==j)twice=true;
            if(twice)continue;
            int v=0;
            while(v<n && votes[v].bin!=bin)v++;
            if(v==n)votes[n++].bin=bin;
            auto &q=calls[j];
            float certainty=(q.bin==bin && q.plausible)?min(1.f,.38f+q.gap*.13f):.62f;
            float w=certainty*min(1.f,.42f+ct[j].x.len/16000);
            votes[v].support+=w;
            votes[v].hits++;
            votes[v].through+=e.direct;
            total+=w;
        }
        if(n==0)return old;
        int v=0;
        for(int j=1;j<n;j++)if(votes[j].support>votes[v].support)v=j;
        auto a=votes[v];
        if(a.bin==old || a.support<total*.66f)return old;
        float strength=a.support-(total-a.support);
        if(strength<.28f)return old;
        Model x(c.x);
        auto &b=bins[a.bin];
        Residual u=residual(x,b,1e16f);
        // A collapsed repeat often has extra coverage with the same
        // relative profile. Require independent support from neighbors.
        float ratio=(x.amp+.001f)/(b.amp+.001f);
        bool repeat=ratio>1.13f && ratio<4.1f && u.shape<10+5*ns;
        if(repeat && a.through>=1 && a.hits>=2 && strength>.84f && x.len<40000 &&
           (u.tnf<9 || a.through>=2)){
            if(old<0 || u.tnf<6 || a.through>=2)return a.bin;
        }
        if(u.chi()>14+3*ns || u.tnf>10)return old;
        float bonus=(a.through?6.5f:3.5f)*min(2.5f,strength);
        if(!a.through && a.hits==1 && x.len>16000)bonus*=.5f;
        float score=assignment_cost(u,b,x);
        if(score<=call.score+bonus && (a.bin==call.bin || old<0 || x.len<35000))return a.bin;
        return old;
    }
    void refine(const Groups& bins,const vector<Call>& calls)const{
        if(edges.empty())return;
        vector<int> labels(ct.size());
        for(int it=0;it<2;it++){
            for(size_t j=0;j<ct.size();j++)labels[j]=ct[j].label;
            int changed=0;
            for(size_t i=0,j;i<edges.size();i=j){
                j=i+1;
                int h=edges[i].tip/2;
                while(j<edges.size() && edges[j].tip/2==h)j++;
                int b=consider(i,j,bins,calls,labels);
                if(b!=labels[h]){ct[h].label=b;changed++;}
            }
            if(verbose)cerr<<"link changes "<<changed<<'\n';
            if(!changed)break;
        }
    }
};
}
