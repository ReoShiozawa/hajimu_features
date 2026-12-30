#include "common.hpp"
#include "output.hpp"
#include "features.hpp"
#include "storage.hpp"
#include "workflow.hpp"

static thread_local Handles<Model> models;
static Value train(Args a,const FitOptions& options){
    return models.add(learn(Table(a[0]),names(a[1]),names(a[2]),options));
}
static Value fit(int n,Args a){
    FitOptions options;
    if(n>=6){
        check(a[4].type==VALUE_BOOL,"標準化は真偽値で指定してください");
        options.method=str(a[3]);
        options.scaling=a[4].boolean?"standard":"none";
        options.unknown=str(a[5]);
    }
    if(n==8){
        options.minCount=integer(a[6],1,maxRows);
        options.maxLevels=integer(a[7],1,maxWidth);
    }
    return train(a,options);
}
template<bool robust> static Value fitScaled(int,Args a){
    FitOptions options;
    options.method="median";
    options.scaling=robust?"robust":"minmax";
    return train(a,options);
}
static Value fitClipped(int,Args a){
    FitOptions options;
    options.method="median";
    options.scaling="robust";
    double lo=num(a[3]),hi=num(a[4]);
    check(0<=lo && lo<hi && hi<=1,"分位点は 0 <= 下限 < 上限 <= 1 で指定してください");
    options.quantiles=make_pair(lo,hi);
    set<string> used;
    for(int i=0;i<len(a[5]);++i){
        const auto& pair=at(a[5],i);
        check(len(pair)==2,"設定は [名前,値] です");
        auto key=str(at(pair,0));
        check(used.insert(key).second,"設定が重複しています: "+key);
        const auto& v=at(pair,1);
        if(key=="scaling") options.scaling=str(v);
        else if(key=="impute") options.method=str(v);
        else if(key=="unknown") options.unknown=str(v);
        else if(key=="min_count") options.minCount=integer(v,1,maxRows);
        else if(key=="max_levels") options.maxLevels=integer(v,1,maxWidth);
        else throw runtime_error("不明な設定です: "+key);
    }
    return train(a,options);
}
static Value strings(const Names& v){
    auto out=hajimu_array();
    for(auto& s:v) hajimu_array_push(&out,textValue(s));
    return out;
}
static Value schema(int,Args a){return strings(models.get(a[0]).header);}
static Value featureNames(int,Args a){return strings(models.get(a[0]).features);}
static Value stats(int,Args a){
    auto& m=models.get(a[0]);
    auto out=hajimu_array();
    for(auto& n:m.numbers){
        auto row=hajimu_array();
        hajimu_array_push(&row,textValue(m.header[n.index]));
        for(double x:{n.fill,n.center,n.scale}) hajimu_array_push(&row,hajimu_number(x));
        hajimu_array_push(&out,row);
    }
    return out;
}
static Value clipLimits(int,Args a){
    auto& m=models.get(a[0]);
    auto out=hajimu_array();
    for(auto& n:m.numbers){
        auto row=hajimu_array();
        hajimu_array_push(&row,textValue(m.header[n.index]));
        hajimu_array_push(&row,n.bounds?hajimu_number(n.bounds->first):hajimu_null());
        hajimu_array_push(&row,n.bounds?hajimu_number(n.bounds->second):hajimu_null());
        hajimu_array_push(&out,row);
    }
    return out;
}
template<bool flags> static Value clipAudit(int,Args a){
    auto& m=models.get(a[0]);
    Table t(a[1]);
    m.validate(t);
    check(t.header.size()*t.count<=4000000,"診断対象が大きすぎます。行を分割してください");
    struct Counts { int low=0,high=0,missing=0; };
    vector<Counts> counts(m.numbers.size());
    vector<int8_t> codes;
    if constexpr(flags) codes.reserve(t.count*m.numbers.size());
    for(int r=1;r<=t.count;r++){
        for(size_t j=0;j<m.numbers.size();++j){
            auto& n=m.numbers[j];
            auto value=number(t.cell(r,n.index),m.header[n.index],r);
            int code=0;
            if(!value){++counts[j].missing;code=2;}
            else if(n.bounds && *value<n.bounds->first){++counts[j].low;code=-1;}
            else if(n.bounds && *value>n.bounds->second){++counts[j].high;code=1;}
            if constexpr(flags) codes.push_back(int8_t(code));
        }
    }
    auto out=hajimu_array();
    if constexpr(flags){
        size_t pos=0;
        for(int r=0;r<t.count;r++){
            auto row=hajimu_array();
            for(size_t j=0;j<m.numbers.size();++j){
                int code=codes[pos++];
                hajimu_array_push(&row,code==2?hajimu_null():hajimu_number(code));
            }
            hajimu_array_push(&out,row);
        }
    }else{
        for(size_t j=0;j<m.numbers.size();++j){
            auto row=hajimu_array();
            hajimu_array_push(&row,textValue(m.header[m.numbers[j].index]));
            auto& c=counts[j];
            for(int x:{c.low,c.high,c.missing}) hajimu_array_push(&row,hajimu_number(x));
            hajimu_array_push(&out,row);
        }
    }
    return out;
}
template<bool categoriesOnly> static Value audit(int,Args a){
    const auto& m=models.get(a[0]);
    Table t(a[1]);
    m.validate(t);
    check(t.header.size()*t.count<=4000000,"診断対象が大きすぎます。行を分割してください");
    vector<int> missing(t.header.size()),unknown(t.header.size()),rare(t.header.size());
    for(int r=1;r<=t.count;r++){
        for(auto& n:m.numbers)
            if(!number(t.cell(r,n.index),t.header[n.index],r)) ++missing[n.index];
        for(auto& c:m.categories){
            int slot=c.lookup(category(t.cell(r,c.index)));
            if(slot<0) ++unknown[c.index];
            else if(slot==c.missingSlot) ++missing[c.index];
            else if(slot==c.rareSlot) ++rare[c.index];
        }
    }
    auto out=hajimu_array();
    if constexpr(categoriesOnly){
        for(auto& c:m.categories){
            int i=c.index;
            auto row=hajimu_array();
            hajimu_array_push(&row,textValue(t.header[i]));
            int kept=t.count-missing[i]-unknown[i]-rare[i];
            for(int x:{int(c.levels.size()),int(c.rare.size()),kept,rare[i],missing[i],unknown[i]})
                hajimu_array_push(&row,hajimu_number(x));
            hajimu_array_push(&out,row);
        }
        return out;
    }
    for(size_t i=0;i<t.header.size();i++){
        auto row=hajimu_array();
        hajimu_array_push(&row,textValue(t.header[i]));
        hajimu_array_push(&row,hajimu_number(missing[i]));
        hajimu_array_push(&row,hajimu_number(unknown[i]));
        hajimu_array_push(&out,row);
    }
    return out;
}
template<bool validateOnly> static Value transformRows(int,Args a){
    auto& m=models.get(a[0]);
    Table t(a[1]);
    m.validate(t);
    check(t.count*m.features.size()<=4000000,"出力が大きすぎます。行を分割してください");
    // 変換エラー時に本体用配列が残らないよう、全行を検査してから返却する。
    vector<vector<double>> matrix;
    for(int r=1;r<=t.count;r++){
        auto values=m.row(t,r);
        if constexpr(!validateOnly) matrix.push_back(std::move(values));
    }
    if constexpr(validateOnly) return hajimu_bool(true);
    auto out=hajimu_array();
    for(auto& values:matrix){
        auto row=hajimu_array();
        for(double x:values) hajimu_array_push(&row,hajimu_number(x));
        hajimu_array_push(&out,row);
    }
    return out;
}
template<bool report> static Value inverse(int,Args a){
    const auto& m=models.get(a[0]);
    int rows=len(a[1]);
    check(rows<=maxRows && rows*m.features.size()<=4000000,"逆変換の対象が大きすぎます");
    vector<Restored> cells(m.header.size());
    auto decode=[&](int r){
        fill(cells.begin(),cells.end(),Restored{});
        decodeRow(m,at(a[1],r),cells.data());
    };
    // 長いラベルの繰り返しによる出力の膨張を確保前に検査する。
    size_t bytes=0;
    for(int r=0;r<rows;r++){
        decode(r);
        for(auto& cell:cells){
            if constexpr(report) bytes+=strlen(cell.state);
            else if(cell.label) bytes+=cell.label->size();
        }
        check(bytes<=maxBytes,"逆変換の出力文字列が多すぎます。行を分割してください");
    }
    auto out=hajimu_array();
    hajimu_array_push(&out,strings(m.header));
    for(int r=0;r<rows;r++){
        decode(r);
        auto row=hajimu_array();
        for(auto& cell:cells){
            if constexpr(report) hajimu_array_push(&row,textValue(cell.state));
            else if(cell.value) hajimu_array_push(&row,hajimu_number(*cell.value));
            else hajimu_array_push(&row,cell.label?textValue(*cell.label):hajimu_null());
        }
        hajimu_array_push(&out,row);
    }
    return out;
}
template<bool numeric> static Value drift(int,Args a){
    const auto& m=models.get(a[0]);
    Table ref(a[1]),now(a[2]);
    for(auto t:{&ref,&now}){
        m.validate(*t);
        check(t->count>0 && t->header.size()*t->count<=4000000,"比較表は1行以上、400万セル以内です");
    }
    auto values=numeric?numericDrift(m,ref,now):categoryDrift(m,ref,now);
    auto out=hajimu_array();
    for(auto& entry:values){
        auto row=hajimu_array();
        hajimu_array_push(&row,textValue(entry.first));
        for(auto x:entry.second) hajimu_array_push(&row,x?hajimu_number(*x):hajimu_null());
        hajimu_array_push(&out,row);
    }
    return out;
}
static Value save(int,Args a){return writeFile(str(a[1]),encode(models.get(a[0])));}
static Value load(int,Args a){return models.add(decode(str(a[0])));}
static Value release(int,Args a){return models.close(a[0]);}

PLUGIN("hajimu_features",
    API("学習","fit",fit,3),
    API("指定学習","fit_with",fit,6),
    API("集約学習","fit_limited",fit,8),
    API("ロバスト学習","fit_robust",fitScaled<true>,3),
    API("最小最大学習","fit_minmax",fitScaled<false>,3),
    API("クリップ学習","fit_clipped",fitClipped,6),
    API("クリップ境界","clip_limits",clipLimits,1),
    API("クリップ診断","clip_report",clipAudit<false>,2),
    API("数値フラグ","numeric_flags",clipAudit<true>,2),
    API("変換","transform",transformRows<false>,2),
    API("逆変換","inverse_transform",inverse<false>,2),
    API("逆変換診断","inverse_report",inverse<true>,2),
    API("数値変化","numeric_drift",drift<true>,3),
    API("カテゴリ変化","category_drift",drift<false>,3),
    API("検証","validate",transformRows<true>,2),
    API("入力診断","input_report",audit<false>,2),
    API("カテゴリ診断","category_report",audit<true>,2),
    API("特徴量名","feature_names",featureNames,1),
    API("入力列","schema",schema,1),
    API("数値統計","numeric_stats",stats,1),
    API("保存","save",save,2),
    API("読込","load",load,1),
    API("解放","release",release,1))
