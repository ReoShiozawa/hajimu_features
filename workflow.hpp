#pragma once

struct Restored {
    optional<double> value;
    const string* label=nullptr;
    const char* state=nullptr;
};

// 予約枠から元の文字列を推測しない。見出し順の位置に戻す。
static void decodeRow(const Model& m,const Value& row,Restored* out){
    check(size_t(len(row))==m.features.size(),"逆変換の特徴量数が一致しません");
    int pos=0;
    for(auto& n:m.numbers){
        double z=num(at(row,pos++));
        auto& cell=out[n.index];
        if(n.bounds){
            auto [lo,hi]=*n.bounds;
            double first=n.project(lo),last=n.project(hi);
            check(first<=z && z<=last,"逆変換値がクリップ範囲外です: "+m.header[n.index]);
            // 端点と範囲外から切り詰めた値は区別できない。
            if(z==first || z==last){
                cell.value=z==first?lo:hi;
                cell.state=first==last?"collapsed":z==first?"lower_or_clipped":"upper_or_clipped";
                continue;
            }
        }
        cell.value=finiteResult(fma(z,n.scale,n.center));
        cell.state=z==n.project(n.fill)?"fill_or_value":"numeric";
    }
    for(auto& c:m.categories){
        auto& cell=out[c.index];
        auto read=[&](int slot,const char* state,const string* label=nullptr){
            double bit=num(at(row,slot));
            if(bit==0) return;
            check(bit==1 && !cell.state,"one-hot の値または選択数が不正です: "+m.header[c.index]);
            cell.state=state;
            cell.label=label;
        };
        for(auto& entry:c.levels) read(entry.second,"known",&entry.first);
        if(c.rareSlot>=0) read(c.rareSlot,"rare");
        read(c.missingSlot,"missing");
        if(m.unknown=="bucket") read(c.missingSlot+1,"unknown");
        if(!cell.state){
            check(m.unknown=="ignore","one-hot の選択がありません: "+m.header[c.index]);
            cell.state="ignored";
        }
    }
}

using Metrics=vector<optional<double>>;
using Drift=vector<pair<string,Metrics>>;

// 同値をまとめて経験分布を進め、両側の分母をそろえて差を求める。
static optional<double> ksDistance(vector<double>& x,vector<double>& y){
    if(x.empty() || y.empty()) return nullopt;
    sort(x.begin(),x.end());
    sort(y.begin(),y.end());
    size_t i=0,j=0;
    int64_t largest=0;
    while(i<x.size() && j<y.size()){
        double v=min(x[i],y[j]);
        while(i<x.size() && x[i]==v) ++i;
        while(j<y.size() && y[j]==v) ++j;
        largest=max(largest,abs(int64_t(i)*int64_t(y.size())-int64_t(j)*int64_t(x.size())));
    }
    return double(largest)/(double(x.size())*y.size());
}

static Drift numericDrift(const Model& m,const Table& ref,const Table& now){
    Drift result;
    for(auto& n:m.numbers){
        const string& name=m.header[n.index];
        auto collect=[&](const Table& t){
            vector<double> values;
            for(int r=1;r<=t.count;r++){
                auto x=number(t.cell(r,n.index),name,r);
                if(x) values.push_back(*x);
            }
            return values;
        };
        auto x=collect(ref),y=collect(now);
        Metrics metrics={double(x.size()),double(y.size()),
                         double(ref.count-x.size())/ref.count,double(now.count-y.size())/now.count,
                         x.empty()?nullopt:optional<double>(stableMean(x)),
                         y.empty()?nullopt:optional<double>(stableMean(y)),ksDistance(x,y)};
        result.emplace_back(name,std::move(metrics));
    }
    return result;
}

struct Frequency {
    int64_t ref=0,now=0;
};
template<class K> static double totalVariation(const map<K,Frequency>& counts,int ref,int now){
    int64_t total=0;
    for(auto& item:counts)
        total+=abs(item.second.ref*now-item.second.now*ref);
    return double(total)/(2.0*ref*now);
}

static Drift categoryDrift(const Model& m,const Table& ref,const Table& now){
    Drift result;
    for(auto& c:m.categories){
        map<string,Frequency> raw;
        map<int,Frequency> slots;
        size_t bytes=0;
        // 集約枠や未知枠の内部で起きる入れ替わりも元の値で計測する。
        auto collect=[&](const Table& t,int64_t Frequency::*side){
            for(int r=1;r<=t.count;r++){
                auto key=category(t.cell(r,c.index));
                auto entry=raw.try_emplace(key);
                if(entry.second){
                    bytes+=key.size();
                    check(raw.size()<=maxCategoryKeys && bytes<=maxBytes,"比較するカテゴリ辞書が大きすぎます");
                }
                ++(entry.first->second.*side);
                ++(slots[c.lookup(key)].*side);
            }
        };
        collect(ref,&Frequency::ref);
        collect(now,&Frequency::now);
        Metrics metrics={totalVariation(raw,ref.count,now.count),totalVariation(slots,ref.count,now.count)};
        // -1 は未知専用。集約枠がない列には未使用の -2 を使う。
        for(int slot:{c.missingSlot,c.rareSlot<0?-2:c.rareSlot,-1}){
            auto f=slots[slot];
            metrics.push_back(double(f.ref)/ref.count);
            metrics.push_back(double(f.now)/now.count);
        }
        result.emplace_back(m.header[c.index],std::move(metrics));
    }
    return result;
}
