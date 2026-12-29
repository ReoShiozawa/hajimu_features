#include "common.hpp"
#include "output.hpp"
#include "features.hpp"
#include "storage.hpp"

static thread_local Handles<Model> models;
static Value fit(int n,Args a){
    bool custom=n==6;
    if(custom) check(a[4].type==VALUE_BOOL,"標準化は真偽値で指定してください");
    return models.add(learn(Table(a[0]),names(a[1]),names(a[2]),custom?str(a[3]):"mean",
                            !custom || a[4].boolean,custom?str(a[5]):"bucket"));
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
static Value audit(int,Args a){
    const auto& m=models.get(a[0]);
    Table t(a[1]);
    m.validate(t);
    check(t.header.size()*t.count<=4000000,"診断対象が大きすぎます。行を分割してください");
    vector<int> missing(t.header.size()),unknown(t.header.size());
    for(int r=1;r<=t.count;r++){
        for(auto& n:m.numbers)
            if(!number(t.cell(r,n.index),t.header[n.index],r)) ++missing[n.index];
        for(auto& c:m.categories){
            auto key=category(t.cell(r,c.index));
            if(key.empty()) ++missing[c.index];
            else if(!c.levels.count(key)) ++unknown[c.index];
        }
    }
    auto out=hajimu_array();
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
static Value save(int,Args a){return writeFile(str(a[1]),encode(models.get(a[0])));}
static Value load(int,Args a){return models.add(decode(str(a[0])));}
static Value release(int,Args a){return models.close(a[0]);}

PLUGIN("hajimu_features",
    API("学習","fit",fit,3),
    API("指定学習","fit_with",fit,6),
    API("変換","transform",transformRows<false>,2),
    API("検証","validate",transformRows<true>,2),
    API("入力診断","input_report",audit,2),
    API("特徴量名","feature_names",featureNames,1),
    API("入力列","schema",schema,1),
    API("数値統計","numeric_stats",stats,1),
    API("保存","save",save,2),
    API("読込","load",load,1),
    API("解放","release",release,1))
