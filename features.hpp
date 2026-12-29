#pragma once
#include <set>
#include <optional>
#include <locale>
#include <limits>

constexpr int maxColumns=4096, maxWidth=32768, maxRows=200000;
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
struct Numeric {
    int index;
    double fill=0,center=0,scale=1;
    void fit(const Table& t,const string& method,bool standardize){
        vector<double> observed;
        for(int r=1;r<=t.count;r++){
            auto x=number(t.cell(r,index),t.header[index],r);
            if(!x) continue;
            observed.push_back(*x);
        }
        check(!observed.empty() || method=="zero","全件欠損: "+t.header[index]);
        double mean=stableMean(observed);
        if(method=="mean") fill=mean;
        if(method=="median"){
            sort(observed.begin(),observed.end());
            size_t mid=observed.size()/2;
            fill=observed[mid];
            if(!(observed.size()%2)) fill=blend(fill,observed[mid-1],0.5);
        }
        if(!standardize) return;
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
    int index;
    map<string,int> levels;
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
            double value=x.value_or(n.fill);
            double diff=value-n.center;
            out[pos++]=finiteResult(isfinite(diff)?diff/n.scale:value/n.scale-n.center/n.scale);
        }
        for(auto& c:categories){
            auto key=category(t.cell(r,c.index));
            auto it=c.levels.find(key);
            pos+=c.levels.size();
            if(key.empty()) out[pos]=1;
            else if(it!=c.levels.end()) out[it->second]=1;
            else if(unknown=="bucket") out[pos+1]=1;
            else if(unknown=="error") throw runtime_error("未知カテゴリ: "+header[c.index]+" 行"+to_string(r+1));
            pos+=1+(unknown=="bucket");
        }
        return out;
    }
};

static Model learn(const Table& t,Names numeric,Names categorical,string method,bool standardize,string unknown){
    check(t.count>0,"訓練行がありません");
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
        n.fit(t,method,standardize);
        m.numbers.push_back(n);
    }
    size_t bytes=0,width=numeric.size();
    for(auto& s:categorical){
        Categorical c{index(s),{}};
        for(int r=1;r<=t.count;r++){
            string key=category(t.cell(r,c.index));
            if(!key.empty() && c.levels.emplace(key,0).second){
                bytes+=key.size();
                check(bytes<=maxBytes && ++width<=maxWidth,"カテゴリ数または容量の上限です");
            }
        }
        m.categories.push_back(std::move(c));
    }
    m.finish();
    return m;
}
