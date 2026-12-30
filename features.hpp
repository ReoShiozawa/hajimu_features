#pragma once
#include <set>
#include <optional>
#include <locale>
#include <limits>

constexpr int maxColumns=4096, maxWidth=32768, maxRows=200000;
constexpr int maxCategoryKeys=200000;
constexpr size_t maxBytes=16*1024*1024;
using Names=vector<string>;

static Names names(const Value& v){
    check(len(v)<=maxColumns,"列数上限です");
    Names out;
    set<string> used;
    for(int i=0;i<len(v);i++){
        auto s=str(at(v,i));
        check(!s.empty() && s.size()<=1024 && s.find_first_not_of(" \t\r\n")!=string::npos,
              "列名が空白または長すぎます");
        check(used.insert(s).second,"列名が重複しています: "+s);
        out.push_back(s);
    }
    return out;
}
struct Table {
    const Value& rows;
    Names header;
    int count;
    explicit Table(const Value& t):rows(t),header(names(at(t,0))),count(len(t)-1){
        check(!header.empty() && count<=maxRows,"列がないか行数の上限を超えています");
        for(int r=1;r<=count;r++)
            check(len(at(t,r))==int(header.size()),"列数不一致: 行"+to_string(r+1));
    }
    const Value& cell(int r,int j)const{return at(at(rows,r),j);}
};

static optional<double> number(const Value& v,const string& column,int r){
    if(v.type==VALUE_NULL) return nullopt;
    if(v.type==VALUE_NUMBER) return num(v);
    check(v.type!=VALUE_STRING || v.string.byte_length<=4096,"数値文字列が長すぎます");
    auto s=str(v);
    if(s.find_first_not_of(" \t\r\n")==string::npos) return nullopt;
    istringstream in(s);
    in.imbue(locale::classic());
    double x;
    if(!(in>>x) || !(in>>ws).eof() || !isfinite(x))
        throw runtime_error("数値が不正です: "+column+" 行"+to_string(r+1));
    return x;
}
static string category(const Value& v){
    if(v.type==VALUE_NULL) return "";
    string s=scalar(v);
    check(s.size()<=4096,"カテゴリ値が長すぎます");
    return s;
}
static double finiteResult(double x){
    check(isfinite(x),"数値計算の範囲を超えました");
    return x;
}
// 異符号の巨大な数でも、差を先に計算してオーバーフローさせない。
static double blend(double x,double y,double weight){
    if(signbit(x)!=signbit(y)) return x*(1-weight)+y*weight;
    return x+(y-x)*weight;
}
// Neumaier補償和。総和が溢れ得る場合だけ2のべき乗で縮小する。
static double stableMean(const vector<double>& values){
    if(values.empty()) return 0;
    auto bounds=minmax_element(values.begin(),values.end());
    if(*bounds.first==*bounds.second) return *bounds.first;
    double largest=max(abs(*bounds.first),abs(*bounds.second));
    int shift=max(0,ilogb(largest)+ilogb(double(values.size()))+3-
                    numeric_limits<double>::max_exponent);
    double total=0,correction=0;
    for(double value:values){
        double x=ldexp(value,-shift),next=total+x;
        correction+=abs(total)>=abs(x)?(total-next)+x:(x-next)+total;
        total=next;
    }
    double mean=ldexp((total+correction)/values.size(),shift);
    return clamp(mean,*bounds.first,*bounds.second);
}
struct FitOptions {
    string method="mean",scaling="standard",unknown="bucket";
    int minCount=1,maxLevels=maxWidth;
    optional<pair<double,double>> quantiles;
};
// 昇順の観測値から、端点を含む線形補間で分位点を求める。
static double quantile(const vector<double>& values,double probability){
    double pos=probability*(values.size()-1);
    size_t i=size_t(pos);
    if(i+1==values.size() || pos==i) return values[i];
    return finiteResult(blend(values[i],values[i+1],pos-i));
}
struct Numeric {
    int index;
    double fill=0,center=0,scale=1;
    optional<pair<double,double>> bounds=nullopt;
    double clip(double x)const{
        return bounds?clamp(x,bounds->first,bounds->second):x;
    }
    double project(double value)const{
        value=clip(value);
        double diff=value-center;
        return isfinite(diff)?diff/scale:value/scale-center/scale;
    }
    void fit(const Table& t,const FitOptions& options){
        auto& method=options.method;
        auto& scaling=options.scaling;
        vector<double> observed;
        for(int r=1;r<=t.count;r++){
            auto x=number(t.cell(r,index),t.header[index],r);
            if(!x) continue;
            observed.push_back(*x);
        }
        check(!observed.empty() || (method=="zero" && !options.quantiles &&
              (scaling=="none" || scaling=="standard")),"全件欠損: "+t.header[index]);
        if(options.quantiles){
            sort(observed.begin(),observed.end());
            bounds=make_pair(quantile(observed,options.quantiles->first),
                             quantile(observed,options.quantiles->second));
            for(double& value:observed) value=clip(value);
        }
        double mean=stableMean(observed);
        if(method=="mean") fill=mean;
        if(!options.quantiles && (method=="median" || scaling=="robust" || scaling=="minmax"))
            sort(observed.begin(),observed.end());
        if(method=="median"){
            size_t mid=observed.size()/2;
            fill=observed[mid];
            if(!(observed.size()%2)) fill=blend(fill,observed[mid-1],0.5);
        }
        fill=clip(fill);
        if(scaling=="none") return;
        if(scaling=="robust" || scaling=="minmax"){
            // 欠損の多い列でも補完値に四分位点を偏らせない。
            bool robust=scaling=="robust";
            center=robust?(method=="median"?fill:quantile(observed,0.5)):observed.front();
            double lo=robust?quantile(observed,0.25):observed.front();
            double hi=robust?quantile(observed,0.75):observed.back();
            if(hi>lo) scale=finiteResult(hi-lo);
            return;
        }
        // 補完後の母標準偏差。二乗和を直接作らず、定数列の除数は1にする。
        int missing=t.count-int(observed.size());
        center=missing?finiteResult(blend(mean,fill,double(missing)/t.count)):mean;
        double magnitude=missing?abs(fill):0;
        for(double x:observed) magnitude=max(magnitude,abs(x));
        if(magnitude==0) return;
        auto delta=[&](double x){
            return signbit(x)==signbit(center)?(x-center)/magnitude:x/magnitude-center/magnitude;
        };
        double norm=missing?sqrt(double(missing))*abs(delta(fill)):0;
        for(double x:observed) norm=hypot(norm,delta(x));
        if(norm>0) scale=finiteResult(magnitude*(norm/sqrt(double(t.count))));
        check(scale>0,"標準偏差が小さすぎます");
    }
};
struct Categorical {
    int index=0;
    map<string,int> levels;
    set<string> rare;
    int rareSlot=-1,missingSlot=-1;

    void group(int minCount,int maxLevels){
        if(minCount==1 && int(levels.size())<=maxLevels) return;
        // 学習中だけ値を頻度に使い、同数なら入力順によらず辞書順を優先する。
        vector<map<string,int>::iterator> ranked;
        for(auto it=levels.begin();it!=levels.end();++it) ranked.push_back(it);
        sort(ranked.begin(),ranked.end(),[](auto a,auto b){
            return a->second==b->second ? a->first<b->first : a->second>b->second;
        });
        for(int i=0;i<int(ranked.size());i++){
            auto it=ranked[i];
            if(i>=maxLevels || it->second<minCount){
                rare.insert(it->first);
                levels.erase(it);
            }
        }
    }
    int lookup(const string& key)const{
        if(key.empty()) return missingSlot;
        auto it=levels.find(key);
        if(it!=levels.end()) return it->second;
        return rare.count(key) ? rareSlot : -1;
    }
};
// 区切り記号をエスケープし、予約枠と同名の実カテゴリも区別する。
static string escaped(const string& s){
    string out;
    for(char c:s){
        if(c=='\\' || c=='=' || c=='#') out+='\\';
        out+=c;
    }
    return out;
}
struct Model {
    Names header,features;
    vector<Numeric> numbers;
    vector<Categorical> categories;
    string unknown="bucket";

    void finish(){
        check(unknown=="bucket" || unknown=="ignore" || unknown=="error","未知カテゴリ方針が不正です");
        set<int> used;
        auto column=[&](int j){
            check(j>=0 && j<int(header.size()) && used.insert(j).second,"列の指定が不正または重複しています");
            return escaped(header[j]);
        };
        size_t bytes=0;
        auto append=[&](string name){
            bytes+=name.size();
            check(bytes<=maxBytes && features.size()<maxWidth,"特徴量の上限です");
            features.push_back(std::move(name));
        };
        for(auto& n:numbers) append(column(n.index));
        for(auto& c:categories){
            auto key=column(c.index);
            for(auto& entry:c.levels){
                entry.second=int(features.size());
                append(key+"="+escaped(entry.first));
            }
            if(!c.rare.empty()){
                c.rareSlot=int(features.size());
                append(key+"#rare");
            }
            c.missingSlot=int(features.size());
            append(key+"#missing");
            if(unknown=="bucket") append(key+"#unknown");
        }
        check(used.size()==header.size(),"全入力列を一度ずつ指定してください。目的変数は除外してください");
    }
    void validate(const Table& t)const{
        check(header.size()==t.header.size(),"入力列数が学習時と異なります");
        for(size_t i=0;i<header.size();i++)
            check(header[i]==t.header[i],"列順または列名の不一致: "+to_string(i+1)+"列目は "+header[i]);
    }
    vector<double> row(const Table& t,int r)const{
        vector<double> out(features.size());
        size_t pos=0;
        for(auto& n:numbers){
            auto x=number(t.cell(r,n.index),header[n.index],r);
            out[pos++]=finiteResult(n.project(x.value_or(n.fill)));
        }
        for(auto& c:categories){
            int slot=c.lookup(category(t.cell(r,c.index)));
            if(slot>=0) out[slot]=1;
            else if(unknown=="bucket") out[c.missingSlot+1]=1;
            else if(unknown=="error") throw runtime_error("未知カテゴリ: "+header[c.index]+" 行"+to_string(r+1));
        }
        return out;
    }
};

static Model learn(const Table& t,Names numeric,Names categorical,const FitOptions& options){
    check(t.count>0,"訓練行がありません");
    auto& method=options.method;
    auto& unknown=options.unknown;
    auto& scaling=options.scaling;
    int minCount=options.minCount,maxLevels=options.maxLevels;
    check(scaling=="none" || scaling=="standard" || scaling=="robust" || scaling=="minmax",
          "尺度の指定が不正です");
    if(options.quantiles || scaling=="robust" || scaling=="minmax")
        check(!numeric.empty(),"数値列が必要です");
    check(method=="mean" || method=="median" || method=="zero","補完方法が不正です");
    check(unknown=="bucket" || unknown=="ignore" || unknown=="error","未知カテゴリ方針が不正です");
    set<string> requested(numeric.begin(),numeric.end());
    requested.insert(categorical.begin(),categorical.end());
    check(numeric.size()+categorical.size()==t.header.size() &&
          requested==set<string>(t.header.begin(),t.header.end()),"入力列を重複・過不足なく指定してください");
    Model m;
    m.header=t.header;
    m.unknown=unknown;
    auto index=[&](const string& name){
        auto it=find(t.header.begin(),t.header.end(),name);
        check(it!=t.header.end(),"列がありません: "+name);
        return int(it-t.header.begin());
    };
    for(auto& s:numeric){
        Numeric n{index(s)};
        n.fit(t,options);
        if(n.bounds){
            finiteResult(n.project(n.bounds->first));
            finiteResult(n.project(n.bounds->second));
        }
        m.numbers.push_back(n);
    }
    size_t bytes=0,keys=0;
    size_t keyLimit=minCount==1 && maxLevels==maxWidth ? maxWidth-numeric.size() : maxCategoryKeys;
    for(auto& s:categorical){
        Categorical c;
        c.index=index(s);
        for(int r=1;r<=t.count;r++){
            string key=category(t.cell(r,c.index));
            if(!key.empty() && ++c.levels[key]==1){
                bytes+=key.size();
                check(bytes<=maxBytes && ++keys<=keyLimit,"カテゴリ数または容量の上限です");
            }
        }
        c.group(minCount,maxLevels);
        m.categories.push_back(std::move(c));
    }
    m.finish();
    return m;
}
