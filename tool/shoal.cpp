#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>

using namespace std;

struct Mapping {
    char *p;
    size_t n;
    Mapping(const char *file) {
        int fd=open(file,O_RDONLY);
        struct stat st;
        if(fd<0 || fstat(fd,&st)) throw runtime_error(string("Cannot open ")+file);
        n=st.st_size;
        p=(char*)mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if(p==MAP_FAILED) throw runtime_error(string("Cannot map ")+file);
    }
    ~Mapping(){munmap(p,n);}
    string_view view() const {return {p,n};}
};

constexpr int K=136, M=16;
int ns;
using Tetra=array<float,K>;
using Cov=array<float,M>;
#include "context.h"
struct Feature {
    int id=-1;
    float unit=1;
    float len=0;
    Cov d{};
    Tetra f{};
};
struct Contig {
    string_view name,seq;
    Feature x;
    int label=-1;
};
vector<Contig> ct;

string_view word(string_view &s){
    size_t i=0;
    while(i<s.size() && (unsigned char)s[i]>32)++i;
    auto r=s.substr(0,i);
    s.remove_prefix(i);
    while(s.size() && (unsigned char)s[0]<=32) s.remove_prefix(1);
    return r;
}

void readseq(string_view fasta, const char *table){
    vector<pair<string_view,string_view>> records;
    size_t j=fasta.find('>');
    while(j!=string_view::npos) {
        size_t k=fasta.find('\n',j),l=fasta.find('>',k);
        if(k==string_view::npos) break;
        auto title=fasta.substr(j+1,k-j-1);
        records.emplace_back(word(title),fasta.substr(k+1,l-k-1));
        j=l;
    }
    ct.resize(records.size());
    for(size_t i=0;i<ct.size();++i){
        ct[i].name=records[i].first;
        ct[i].seq=records[i].second;
    }
    if(ct.empty()) throw runtime_error("No sequences in input");
    ifstream in(table);
    string line;
    if(!getline(in,line))throw runtime_error("No depth table");
    string_view head(line);
    int cols=0;
    while(head.size()){word(head);cols++;}
    ns=min(M,max(1,(cols-3)/2));
    unordered_map<string_view,int> index;
    size_t i=0;
    while(getline(in,line)){
        string_view s(line);
        auto name=word(s);
        if(name.empty())continue;
        size_t pos=i++;
        if(pos>=ct.size() || ct[pos].name!=name){
            if(index.empty()) {
                index.reserve(ct.size());
                for(size_t a=0;a<ct.size();a++) index[ct[a].name]=a;
            }
            auto it=index.find(name);
            if(it==index.end()) continue;
            pos=it->second;
        }
        word(s);
        if(cols>3)word(s);
        for(int a=0;a<ns;a++) {
            auto v=word(s);
            float f=0;
            if(!v.empty())from_chars(v.data(),v.data()+v.size(),f);
            if(isfinite(f) && f>0)ct[pos].x.d[a]=sqrtf(f);
            word(s);
        }
    }
}

bool verbose=false;
float signature_scale=1;
#include "signature.h"
float sq(float x){return x*x;}
float delta(const Tetra&a,const Tetra&b){
    float s=0;
    #pragma omp simd reduction(+:s)
    for(int i=0;i<K;i++)s+=sq(a[i]-b[i]);
    return s;
}
#include "cluster.h"
#include "links.h"
void solve() {
    vector<int> order(ct.size());
    iota(order.begin(),order.end(),0);
    sort(order.begin(),order.end(),[](int a,int b){return ct[a].x.len>ct[b].x.len;});
    double bases=0;
    for(auto &c:ct)bases+=c.x.len;
    Groups groups=seed(order,bases);
    summarize(groups);
    refit(groups,order,6000);
    summarize(groups);
    auto calls=classify(groups);
    links::Network network;
    network.build();
    network.refine(groups,calls);
    if(none_of(ct.begin(),ct.end(),[](auto&c){return c.label>=0;}))ct[order[0]].label=0;
}
int main(int argc,char**argv) try {
    if(argc!=6)throw runtime_error("Usage: run.sh contigs.fna depth.tsv bams out.tsv threads");
    omp_set_num_threads(max(1,atoi(argv[5])));
    // argv[3] is the optional BAM manifest. The depth table is sufficient.
    Mapping fasta(argv[1]);
    readseq(fasta.view(),argv[2]);
    verbose=getenv("SHOAL_LOG");
    signature::compute();
    solve();
    ofstream out(argv[4]);
    for(const auto &c:ct) if(c.label>=0) out<<c.name<<"\ts"<<c.label+1<<'\n';
    out.close();
    if(!out)throw runtime_error("Cannot write output");
    return 0;
} catch(const exception &e){cerr<<e.what()<<'\n';return 1;}
