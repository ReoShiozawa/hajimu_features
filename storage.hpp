#pragma once
// 誤破損の検出用。信頼できるモデルだけを読み込むこと。
static uint64_t checksum(const string& data){
    uint64_t h=14695981039346656037ULL;
    for(unsigned char c:data) h=(h^c)*1099511628211ULL;
    return h;
}
static string encode(const Model& m){
    // クリップ境界がある場合だけ HJF3 とし、既存の保存形式は維持する。
    bool clipped=!m.numbers.empty() && m.numbers.front().bounds.has_value();
    bool grouped=clipped || any_of(m.categories.begin(),m.categories.end(),[](auto& c){return !c.rare.empty();});
    ostringstream out;
    out.imbue(locale::classic());
    out<<setprecision(17)<<m.unknown<<' '<<m.header.size()<<' '<<m.numbers.size()<<'\n';
    for(auto& name:m.header) out<<quoted(name)<<'\n';
    for(auto& n:m.numbers){
        check(n.bounds.has_value()==clipped,"クリップ境界が不揃いです");
        out<<n.index<<' '<<n.fill<<' '<<n.center<<' '<<n.scale;
        if(clipped) out<<' '<<n.bounds->first<<' '<<n.bounds->second;
        out<<'\n';
    }
    for(auto& c:m.categories){
        out<<c.index<<' '<<c.levels.size();
        if(grouped) out<<' '<<c.rare.size();
        out<<'\n';
        for(auto& entry:c.levels) out<<quoted(entry.first)<<'\n';
        for(auto& key:c.rare) out<<quoted(key)<<'\n';
    }
    auto body=out.str();
    string data=(clipped?"HJF3 ":grouped?"HJF2 ":"HJF1 ")+to_string(checksum(body))+"\n"+body;
    check(data.size()<=maxBytes,"モデルが16MiBを超えています");
    return data;
}
static Model decode(const string& path){
    error_code ec;
    check(fs::is_regular_file(fs::u8path(path),ec),"モデルは通常ファイルを指定してください");
    ifstream in(fs::u8path(path),ios::binary|ios::ate);
    auto size=in.tellg();
    check(size>0 && size<=streamoff(maxBytes),"モデルが開けないかサイズが不正です");
    string data(size_t(size),' ');
    check(bool(in.seekg(0).read(data.data(),size)) && data.find('\0')==string::npos,"読み込み失敗");
    auto end=data.find('\n');
    check(end<32,"モデル形式が不正です");
    string body=data.substr(end+1);
    bool clipped=data.compare(0,5,"HJF3 ")==0;
    bool grouped=clipped || data.compare(0,5,"HJF2 ")==0;
    check(data.substr(0,end)==(clipped?"HJF3 ":grouped?"HJF2 ":"HJF1 ")+to_string(checksum(body)),
          "モデル形式またはチェックサムが不正です");
    istringstream src(body);
    src.imbue(locale::classic());
    Model m;
    int cols,numeric;
    check(bool(src>>setw(7)>>m.unknown>>cols>>numeric) && cols>0 && cols<=maxColumns &&
          numeric>=0 && numeric<=cols,"モデル列数が不正です");
    set<string> seen;
    for(int i=0;i<cols;i++){
        string key;
        check(bool(src>>quoted(key)) && key.size()<=1024 && key.find_first_not_of(" \t\r\n")!=string::npos &&
              seen.insert(key).second,"モデル列名が不正です");
        m.header.push_back(key);
    }
    for(int i=0;i<numeric;i++){
        Numeric n{};
        check(bool(src>>n.index>>n.fill>>n.center>>n.scale) && isfinite(n.fill) &&
              isfinite(n.center) && isfinite(n.scale) && n.scale>0,"補完値または係数が不正です");
        if(clipped){
            double lo,hi;
            check(bool(src>>lo>>hi) && isfinite(lo) && isfinite(hi) && lo<=n.fill && n.fill<=hi,
                  "クリップ境界が不正です");
            n.bounds=make_pair(lo,hi);
            finiteResult(n.project(lo));
            finiteResult(n.project(hi));
        }
        m.numbers.push_back(n);
    }
    int remaining=maxWidth,keysLeft=maxCategoryKeys;
    for(int i=numeric;i<cols;i++){
        Categorical c{};
        int count,rareCount=0;
        check(bool(src>>c.index>>count) && count>=0 && count<=remaining && count<=keysLeft,
              "カテゴリ数が不正です");
        if(grouped) check(bool(src>>rareCount) && rareCount>=0 && rareCount<=keysLeft-count,
                          "集約カテゴリ数が不正です");
        remaining-=count;
        keysLeft-=count+rareCount;
        for(int j=0;j<count+rareCount;j++){
            string key;
            check(bool(src>>quoted(key)) && !key.empty() && key.size()<=4096,"カテゴリが不正です");
            if(j<count) check(c.levels.emplace(key,0).second,"カテゴリが不正です");
            else check(!c.levels.count(key) && c.rare.insert(key).second,"集約カテゴリが重複しています");
        }
        m.categories.push_back(std::move(c));
    }
    m.finish();
    check(encode(m)==data,"モデルの内容が不正です");
    return m;
}
