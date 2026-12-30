// Build all 14 layouts for one partition, without allocating a vocabulary-sized
// counter for every article. Unoccupied slots are represented by -1.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void select_slots(int n, int vocab, const int32_t *ids,
    const int64_t *offsets, const double *idf, const int32_t *groups,
    const double *race, int32_t *out) {
    constexpr int W=128;
    std::vector<int> count(vocab), position(vocab,-1), unique;
    auto better=[&](int a,int b){
        if (b<0) return a>=0;
        if (a<0) return false;
        double x=count[a]*idf[a], y=count[b]*idf[b];
        return x==y ? a<b : x>y;
    };
    for (int doc=0;doc<n;++doc) {
        auto slot=[&](int method){return out+(method*n+doc)*W;};
        auto single=slot(0), dual=slot(6);
        int used=0;
        unique.clear();
        for (auto i=offsets[doc];i<offsets[doc+1];++i) {
            int t=ids[i];
            if (++count[t]==1) unique.push_back(t);
            // R01: a score can only increase for the token just observed.
            if (position[t]<0) {
                int s=used;
                if (used<W) ++used;
                else {
                    s=0;
                    for (int j=1;j<W;j++)
                        if (better(single[s],single[j])) s=j;
                }
                if (better(t,single[s])) {
                    if (single[s]>=0) position[single[s]]=-1;
                    single[s]=t;
                    position[t]=s;
                }
            }
            // R04: existing entries stay put. The first choice wins for two holes.
            int a=groups[t], b=groups[vocab+t];
            if (dual[a]==t || dual[b]==t) continue;
            int s=better(dual[a],dual[b]) ? b : a;
            if (better(t,dual[s])) dual[s]=t;
        }
        std::sort(unique.begin(),unique.end(),better);
        std::copy_n(unique.begin(),used,slot(13));
        std::sort(slot(13),slot(13)+used);
        // R02, R03, R05, R06: take highest scores within each group,
        // then order retained IDs only within the group, padding on the right.
        for (int family=0;family<2;family++) {
            for (int level=0;level<5;level++) {
                int cap=1<<level;
                auto dest=slot(1+family*6+level);
                std::array<int,W> fill{};
                for (int t:unique) {
                    int g=family ? groups[(2+level)*vocab+t] : groups[t]%(W/cap);
                    if (fill[g]<cap) dest[g*cap+fill[g]++]=t;
                }
                if (cap>1) for (int g=0;g<W/cap;g++)
                    std::sort(dest+g*cap,dest+g*cap+fill[g]);
            }
        }
        // R07: each column selects the smallest exponential race time.
        std::array<double,W> best;
        best.fill(std::numeric_limits<double>::infinity());
        for (int t:unique) {
            double score=count[t]*idf[t];
            for (int j=0;j<W;j++) {
                double value=race[t*W+j]/score;
                if (value<best[j] || (value==best[j] && t<slot(12)[j])) {
                    best[j]=value;
                    slot(12)[j]=t;
                }
            }
            count[t]=0;
            position[t]=-1;
        }
    }
}
