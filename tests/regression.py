"""Run native API checks in isolated Hajimu processes."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
runtime = Path(sys.argv[1]).resolve()
plugin = root / "hajimu_features.hjp"


def fixture(version, body):
    # 読込時の構造検査を試すため、不正な辞書にも正しいチェックサムを付ける。
    h = 14695981039346656037
    for byte in body:
        h = ((h ^ byte) * 1099511628211) % (1 << 64)
    return f"HJF{version} {h}\n".encode() + body


def run(path, expected, cwd):
    result = subprocess.run([runtime.as_posix(), path.as_posix()], cwd=cwd, timeout=30, capture_output=True,
                            encoding="utf-8")
    actual = result.stdout.splitlines()
    if result.returncode or actual != expected:
        raise AssertionError((path.name, actual, expected, result.stderr))
    print(f"{path.name}: {len(expected)} checks passed")


run(root / "examples/quickstart.jp", [
    "[年齢, 地域=大阪, 地域=東京, 地域#missing, 地域#unknown]",
    "[[-1, 0, 1, 0, 0], [1, 1, 0, 0, 0]]",
    "[[2, 0, 0, 0, 1], [0, 0, 0, 1, 0]]",
], root)

with tempfile.TemporaryDirectory(dir=root) as tmp:
    folder = Path(tmp)
    shutil.copyfile(plugin, folder / plugin.name)
    shutil.copyfile(root / "examples/advanced.jp", folder / "advanced.jp")
    run(folder / "advanced.jp", [
        "[量, 区分=A, 区分#rare, 区分#missing, 区分#unknown]",
        "[[区分, 量], [A, 3], [null, 2], [null, 5], [null, 3]]",
        "[[区分, 量], [known, numeric], [rare, fill_or_value], [unknown, numeric], [missing, numeric]]",
        "[[量, 4, 3, 0, 0.25, 2, 3.66667, 0.5]]",
        "[[区分, 0.5, 0.5, 0, 0.25, 0.5, 0.25, 0, 0.25]]",
    ], folder)

    shutil.copyfile(root / "examples/workflow.jp", folder / "workflow.jp")
    run(folder / "workflow.jp", [
        "[[件数, 1, 3], [時間, 20, 40]]",
        "[[件数, 0, 1, 0], [時間, 1, 0, 1]]",
        "[[0, -1], [1, 0], [0, null]]",
        "[[0, -0.5], [0.5, 0.25], [-0.5, 0]]",
        "[[時間, 件数], [20, 2], [35, 3], [30, 1]]",
        "[[時間, 件数], [lower_or_clipped, fill_or_value], [numeric, upper_or_clipped], [fill_or_value, lower_or_clipped]]",
    ], folder)

    def check(name, code, expected):
        path = folder / (name + ".jp")
        path.write_text(f'取り込む "{plugin.as_posix()}" として F\n' + code, encoding="utf-8")
        run(path, expected, folder)

    check("train", '''
var trainRows=[["city","x","k"],["B"," 1 ",7],["A","3",7]]
var m=F["fit"](trainRows,["k","x"],["city"])
var testRows=[["city","x","k"],["C",101,7],["",null,7],[null,"",7]]
print(F["入力列"](m))
print(F["feature_names"](m))
print(F["numeric_stats"](m))
print(F["検証"](m,testRows))
print(F["変換"](m,testRows))
print(F["数値統計"](m))
print(F["transform"](m,trainRows))
print(F["transform"](m,[["city","x","k"]]))
print(F["保存"](m,"model.hjf"))
print(F["release"](m))
print(is_null(F["schema"](m)))
print(F["エラー情報"]()[0])
print(F["last_error"]())
''', [
        "[city, x, k]", "[k, x, city=A, city=B, city#missing, city#unknown]",
        "[[k, 7, 7, 1], [x, 2, 2, 1]]", "真",
        "[[0, 99, 0, 0, 0, 1], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, 0]]",
        "[[k, 7, 7, 1], [x, 2, 2, 1]]",
        "[[0, -1, 0, 1, 0, 0], [0, 1, 1, 0, 0, 0]]",
        "[]", "真", "真", "真", "hajimu_features", "無効なハンドルです",
    ])

    original = (folder / "model.hjf").read_bytes()
    legacy = fixture(1, b'bucket 3 2\n"city"\n"x"\n"k"\n2 7 7 1\n1 2 2 1\n0 2\n"A"\n"B"\n')
    assert original == legacy
    (folder / "corrupt.hjf").write_bytes(original[:-2] + b"Z\n")
    (folder / "short.hjf").write_bytes(original[:20])
    check("restore", '''
var m=F["読込"]("model.hjf")
print(F["schema"](m))
print(F["特徴量名"](m))
print(F["transform"](m,[["city","x","k"],["C",101,7],["B","",7]]))
print(F["save"](m,"copy.hjf"))
print(is_null(F["load"]("corrupt.hjf")))
print(is_null(F["load"]("short.hjf")))
print(is_null(F["load"]("absent.hjf")))
print(is_null(F["save"](m,"absent/file.hjf")))
print(F["解放"](m))
print(len(F["error_info"]()))
''', [
        "[city, x, k]", "[k, x, city=A, city=B, city#missing, city#unknown]",
        "[[0, 99, 0, 0, 0, 1], [0, 0, 0, 1, 0, 0]]",
        "真", "真", "真", "真", "真", "真", "0",
    ])
    if (folder / "copy.hjf").read_bytes() != original:
        raise AssertionError("model did not round-trip")

    check("policies", '''
var m=F["指定学習"]([["x","c"],[1,"A"],[5,"A"],[8,null],[100,"B"],[null,""]],["x"],["c"],"median",false,"ignore")
print(F["transform"](m,[["x","c"],["","new"],["1e2",null]]))
var z=F["fit_with"]([["x"],[null],[""]],["x"],[],"zero",true,"bucket")
print(F["transform"](z,[["x"],[""],[10]]))
var k=F["fit_with"]([["c"],["x"],["#unknown"]],[],["c"],"mean",true,"error")
print(F["feature_names"](k))
print(is_null(F["validate"](k,[["c"],["y"]])))
print(F["transform"](k,[["c"],["#unknown"],[null]]))
var s=F["fit"]([["x"],[1],[3],[null]],["x"],[])
print(F["transform"](s,[["x"],[1],[null],[3]]))
print(F["save"](s,"fraction.hjf"))
print(F["transform"](F["load"]("fraction.hjf"),[["x"],[3]]))
''', ["[[6.5, 0, 0, 0], [100, 0, 0, 1]]", "[[0], [10]]",
      r"[c=\#unknown, c=x, c#missing]", "真", "[[1, 0, 0], [0, 0, 1]]",
      "[[-1.22474], [0], [1.22474]]", "真", "[[1.22474]]"])

    check("boundaries", '''
var t=[["x"],["1e308"],["-1e308"]]
var m=F["fit"](t,["x"],[])
print(F["transform"](m,t))
var cats=[["c","d"],["A","a"],["B","b"]]
var k=F["fit"](cats,[],["d","c"])
print(F["transform"](k,[["c","d"],["A","z"],[null,"b"]]))
print(F["validate"](k,cats))
print(F["save"](k,"copy.hjf"))
print(F["feature_names"](F["load"]("copy.hjf")))
''', ["[[1], [-1]]", "[[0, 0, 0, 1, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0, 1, 0]]",
      "真", "真", "[d=a, d=b, d#missing, d#unknown, c=A, c=B, c#missing, c#unknown]"])

    check("report", '''
var m=F["load"]("model.hjf")
var rows=[["city","x","k"],["C",null,7],["C"," ",7],["",10,null]]
print(F["入力診断"](m,rows))
print(F["input_report"](m,[["city","x","k"]]))
print(F["numeric_stats"](m))
var strict=F["fit_with"]([["c"],["A"]],[],["c"],"mean",false,"error")
print(F["input_report"](strict,[["c"],["B"],[null]]))
print(is_null(F["validate"](strict,[["c"],["B"]])))
var first=F["fit"]([["x"],[10000000000000000],[1],[-10000000000000000]],["x"],[])
var second=F["fit"]([["x"],[10000000000000000],[-10000000000000000],[1]],["x"],[])
print(F["numeric_stats"](first)[0][1])
print(F["numeric_stats"](second)[0][1])
print(F["save"](first,"stable.hjf"))
print(F["numeric_stats"](F["load"]("stable.hjf"))[0][1])
''', ["[[city, 1, 2], [x, 2, 0], [k, 1, 0]]",
      "[[city, 0, 0], [x, 0, 0], [k, 0, 0]]", "[[k, 7, 7, 1], [x, 2, 2, 1]]",
      "[[c, 1, 1]]", "真", "0.333333", "0.333333", "真", "0.333333"])

    check("group", '''
var rows=[["c","x","d"],["B",1,"q"],["A",2,"q"],["B",3,"q"],["A",4,"q"],["C",5,"q"]]
var m=F["集約学習"](rows,["x"],["d","c"],"median",false,"bucket",2,1)
print(F["feature_names"](m))
print(F["カテゴリ診断"](m,rows))
print(F["save"](m,"group.hjf"))
var reversed=F["fit_limited"]([["c"],["A"],["B"],["A"],["B"],["C"]],[],["c"],"mean",true,"ignore",2,1)
print(F["feature_names"](reversed))
print(F["transform"](reversed,[["c"],["B"],["other"],[null]]))
var strict=F["fit_limited"]([["c"],["#rare"],["#rare"],["Z"]],[],["c"],"zero",true,"error",2,4)
print(F["feature_names"](strict))
print(F["validate"](strict,[["c"],["Z"]]))
print(is_null(F["transform"](strict,[["c"],["unseen"]])))
print(F["category_report"](strict,[["c"],["Z"],["unseen"],[""],["#rare"]]))
var allRare=F["fit_limited"]([["c"],["A"],["B"]],[],["c"],"mean",true,"bucket",2,3)
print(F["transform"](allRare,[["c"],["A"],[null],["C"]]))
var same=F["fit_limited"]([["city","x","k"],["B",1,7],["A",3,7]],["k","x"],["city"],"mean",true,"bucket",1,2)
print(F["save"](same,"same.hjf"))
var ranked=F["fit_limited"]([["c"],["A"],["Z"],["Z"],[null],[null],[null]],[],["c"],"mean",true,"bucket",1,1)
print(F["feature_names"](ranked))
print(F["category_report"](ranked,[["c"],["A"],["A"],["A"],["Z"]]))
''', ["[x, d=q, d#missing, d#unknown, c=A, c#rare, c#missing, c#unknown]",
      "[[d, 1, 0, 5, 0, 0, 0], [c, 1, 2, 2, 3, 0, 0]]", "真",
      "[c=A, c#rare, c#missing]", "[[0, 1, 0], [0, 0, 0], [0, 0, 1]]",
      r"[c=\#rare, c#rare, c#missing]", "真", "真", "[[c, 1, 1, 1, 1, 1, 1]]",
      "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]", "真",
      "[c=Z, c#rare, c#missing, c#unknown]", "[[c, 1, 1, 1, 3, 0, 0]]"])
    assert (folder / "same.hjf").read_bytes() == legacy
    grouped = (folder / "group.hjf").read_bytes()
    assert grouped.startswith(b"HJF2 ")
    check("restore_group", '''
var m=F["load"]("group.hjf")
var t=[["c","x","d"],["B",null,"q"],["D",8,"q"],[null,2,"?"]]
print(F["transform"](m,t))
print(F["input_report"](m,t))
print(F["category_report"](m,t))
print(F["category_report"](m,[["c","x","d"]]))
print(F["save"](m,"group-copy.hjf"))
print(F["category_report"](F["load"]("model.hjf"),[["city","x","k"],["A",1,7]]))
''', ["[[3, 1, 0, 0, 0, 1, 0, 0], [8, 1, 0, 0, 0, 0, 0, 1], [2, 0, 0, 1, 0, 0, 1, 0]]",
      "[[c, 1, 1], [x, 1, 0], [d, 0, 1]]", "[[d, 1, 0, 2, 0, 0, 1], [c, 1, 2, 0, 1, 1, 1]]",
      "[[d, 1, 0, 0, 0, 0, 0], [c, 1, 2, 0, 0, 0, 0]]", "真", "[[city, 2, 0, 1, 0, 0, 0]]"])
    assert (folder / "group-copy.hjf").read_bytes() == grouped
    check("wide", '''
var t=[["c"]]
var i=0
while i<32769:
    追加(t,[i])
    i=i+1
end
var m=F["fit_limited"](t,[],["c"],"mean",false,"bucket",1,2)
print(F["feature_names"](m))
print(F["category_report"](m,t))
print(is_null(F["fit"](t,[],["c"])))
''', ["[c=0, c=1, c#rare, c#missing, c#unknown]", "[[c, 2, 32767, 2, 32767, 0, 0]]", "真"])
    check("inverse", '''
var m=F["load"]("model.hjf")
var x=F["transform"](m,[["city","x","k"],["B",3,7],["Z","",8],[null,2,9]])
print(F["inverse_transform"](m,x))
print(F["inverse_report"](m,x))
print(F["逆変換"](m,[]))
var g=F["load"]("group.hjf")
var t=[["c","x","d"],["A",7,"q"],["B",null,"q"],["new",1,""]]
print(F["逆変換診断"](g,F["transform"](g,t)))
var k=F["fit_with"]([["c"],["#rare"],[true]],[],["c"],"zero",false,"ignore")
var z=F["transform"](k,[["c"],["#rare"],[true],["new"]])
print(F["inverse_transform"](k,z))
print(F["inverse_report"](k,z))
var large=F["fit"]([["v"],["1e308"],["-1e308"]],["v"],[])
print(is_null(F["inverse_transform"](large,[[2]])))
print(F["inverse_transform"](large,[[1],[-1]]))
''', ["[[city, x, k], [B, 3, 7], [null, 2, 8], [null, 2, 9]]",
      "[[city, x, k], [known, numeric, fill_or_value], [unknown, fill_or_value, numeric], [missing, fill_or_value, numeric]]",
      "[[city, x, k]]", "[[c, x, d], [known, numeric, known], [rare, fill_or_value, known], [unknown, numeric, missing]]",
      "[[c], [#rare], [true], [null]]", "[[c], [known], [known], [ignored]]", "真", "[[v], [1e+308], [-1e+308]]"])

    check("drift", '''
var a=[["x","c"],[1,"A"],[1,"A"],[2,"B"],[2,"C"]]
var b=[["x","c"],[1,"A"],[2,"A"],[2,"C"],[null,"C"]]
var m=F["fit_limited"](a,["x"],["c"],"mean",true,"error",2,1)
print(F["numeric_drift"](m,a,b))
print(F["category_drift"](m,a,b))
print(F["category_drift"](m,[["x","c"],[0,"new"]],[["x","c"],[0,"other"]]))
print(F["numeric_drift"](m,a,a))
print(F["numeric_drift"](m,[["x","c"],[null,"A"]],a))
print(F["numeric_drift"](m,a,[["x","c"],[100,"A"]]))
print(F["category_drift"](F["fit"](a,["x"],["c"]),a,[["x","c"],[3,"new"]]))
print(F["numeric_stats"](m))
''', ["[[x, 4, 3, 0, 0.25, 1.5, 1.66667, 0.166667]]",
      "[[c, 0.25, 0, 0, 0, 0.5, 0.5, 0, 0]]", "[[c, 1, 0, 0, 0, 0, 0, 1, 1]]",
      "[[x, 4, 4, 0, 0, 1.5, 1.5, 0]]", "[[x, 0, 4, 1, 0, null, 1.5, null]]",
      "[[x, 4, 1, 0, 0, 1.5, 100, 1]]", "[[c, 1, 1, 0, 0, 0, 0, 0, 1]]",
      "[[x, 1.5, 1.5, 0.5]]"])

    check("fractional", '''
var m=F["load"]("fraction.hjf")
var original=[["x"],[0.125],[7.25],[null],[-3.5]]
var scaled=F["transform"](m,original)
var restored=F["inverse_transform"](m,scaled)
print(restored)
var delta=restored[1][0]-0.125
print(delta<0.000000000001)
print(delta> -0.000000000001)
print(F["inverse_report"](m,scaled))
print(F["category_drift"](m,original,original))
var g=F["load"]("group.hjf")
var ref=[["c","x","d"],["A",2,"q"],["B",5,"q"]]
var recentRows=[["c","x","d"],["C",null,"q"],[null,5,"unknown"],["A",3,"q"]]
print(F["category_drift"](g,ref,recentRows))
print(F["numeric_drift"](g,ref,recentRows))
print(F["inverse_transform"](g,F["transform"](g,recentRows)))
''', ["[[x], [0.125], [7.25], [2], [-3.5]]", "真", "真",
      "[[x], [numeric], [numeric], [fill_or_value], [numeric]]", "[]",
      "[[d, 0.333333, 0.333333, 0, 0, 0, 0, 0, 0.333333], [c, 0.666667, 0.333333, 0, 0.333333, 0.5, 0.333333, 0, 0]]",
      "[[x, 2, 2, 0, 0.333333, 3.5, 4, 0.5]]",
      "[[c, x, d], [null, 3, q], [null, 5, null], [A, 3, q]]"])

    check("scaling", '''
var t=[["x","k"],[1,7],[2,7],[3,7],[4,7],[100,7],[null,null]]
var r=F["ロバスト学習"](t,["x","k"],[])
print(F["numeric_stats"](r))
print(F["transform"](r,[["x","k"],[100,9],[null,null]]))
print(F["clip_limits"](r))
print(F["save"](r,"robust.hjf"))
var m=F["fit_minmax"](t,["x","k"],[])
print(F["numeric_stats"](m))
print(F["transform"](m,[["x","k"],[1,7],[100,7],[199,9]]))
var c=F["fit_clipped"]([["x","c"],[0,"A"],[10,"B"],[20,"A"],[90,"C"],[null,"A"]],["x"],["c"],0.25,0.75,[["scaling","minmax"],["impute","mean"],["max_levels",1],["min_count",2],["unknown","ignore"]])
print(F["clip_limits"](c))
print(F["numeric_stats"](c))
print(F["feature_names"](c))
print(F["save"](c,"clip.hjf"))
var flatModel=F["fit_clipped"]([["x"],[7],[7]],["x"],[],0,1,[])
print(F["transform"](flatModel,[["x"],[2],[100],[null]]))
print(F["inverse_report"](flatModel,[[0]]))
var rawModel=F["fit_clipped"]([["x"],[2],[8]],["x"],[],0,1,[["impute","zero"],["scaling","none"]])
print(F["transform"](rawModel,[["x"],[-1],[10],[null]]))
var normalModel=F["fit_clipped"]([["x"],[1],[3]],["x"],[],0.25,0.75,[["scaling","standard"]])
print(F["numeric_stats"](normalModel))
print(F["transform"](normalModel,[["x"],[-10],[99]]))
var evenModel=F["fit_robust"]([["x"],[0.1],[0.2],[null]],["x"],[])
print(F["transform"](evenModel,[["x"],[null]])[0][0]==0)
''', ["[[x, 3, 3, 2], [k, 7, 7, 1]]", "[[48.5, 2], [0, 0]]",
      "[[x, null, null], [k, null, null]]", "真", "[[x, 3, 1, 99], [k, 7, 7, 1]]",
      "[[0, 0], [1, 0], [2, 2]]", "[[x, 7.5, 37.5]]", "[[x, 18.75, 7.5, 30]]",
      "[x, c=A, c#rare, c#missing]", "真", "[[0], [0], [0]]", "[[x], [collapsed]]",
      "[[2], [8], [2]]", "[[x, 2, 2, 0.5]]", "[[-1], [1]]", "真"])
    assert (folder / "robust.hjf").read_bytes().startswith(b"HJF1 ")
    assert (folder / "clip.hjf").read_bytes().startswith(b"HJF3 ")
    check("restore_clip", '''
var m=F["load"]("clip.hjf")
var t=[["x","c"],[-1,"B"],[15,"D"],[100,"A"],[null,null],[7.5,"C"],[37.5,"C"]]
print(F["clip_report"](m,t))
print(F["numeric_flags"](m,t))
print(F["transform"](m,t))
print(F["clip_limits"](m))
print(F["save"](m,"clip-copy.hjf"))
print(F["transform"](F["load"]("robust.hjf"),[["x","k"],[1,7]]))
print(is_null(F["inverse_transform"](m,[[1.1,1,0,0]])))
print(F["numeric_flags"](m,[["x","c"]]))
''', ["[[x, 1, 1, 1]]", "[[-1], [0], [1], [null], [0], [0]]",
      "[[0, 0, 1, 0], [0.25, 0, 0, 0], [1, 1, 0, 0], [0.375, 0, 0, 1], [0, 0, 1, 0], [1, 0, 1, 0]]",
      "[[x, 7.5, 37.5]]", "真", "[[-1, 0]]", "真", "[]"])
    assert (folder / "clip-copy.hjf").read_bytes() == (folder / "clip.hjf").read_bytes()
    invalid = [
        'F["fit_robust"]([["x"],[null]],["x"],[])',
        'F["最小最大学習"]([["x"],["-1e308"],["1e308"]],["x"],[])',
        'F["fit_clipped"]([["x"],[null]],["x"],[],0,1,[["impute","zero"]])',
        'F["fit_clipped"]([["x"],["c"]],[],["x"],0,1,[])',
        'F["clip_limits"](0)',
        'F["clip_report"](m,[["x","city","k"],[1,"c",0]])',
        'F["numeric_flags"](m,[["city","x","k"],["A","bad",2]])',
        'F["inverse_transform"](m,[[0]])',
        'F["inverse_report"](m,[[0,0,0,0,0,0]])',
        'F["inverse_transform"](m,[[0,0,1,0,0,0],[1,2,1,0,1,0]])',
        'F["inverse_transform"](m,[[0,0,0.5,0,0,0]])',
        'F["inverse_report"](m,[[0,"x",1,0,0,0]])',
        'F["inverse_transform"](0,[])',
        'F["numeric_drift"](m,[["city","x","k"]],[["city","x","k"],["A",2,3]])',
        'F["数値変化"](m,[["city","x","k"],["A","bad",3]],[["city","x","k"],["A",1,3]])',
        'F["カテゴリ変化"](m,[["city","x","k"],[[],2,3]],[["city","x","k"],["A",2,3]])',
        'F["category_drift"](m,[["city","x","k"],["A",2,3]],[["x","city","k"],[2,"A",3]])',
        'F["category_report"](m,[["wrong"]])',
        'F["カテゴリ診断"](m,[["city","x","k"],["A","bad",7]])',
    ]
    for args in ['-0.1,1,[]', '0,1.1,[]', '0.5,0.5,[]', '1,0,[]', '0,1,null',
                 '0,1,[["scaling","log"]]', '0,1,[["min_count",0]]', '0,1,[["foo",1]]',
                 '0,1,[["max_levels",1],["max_levels",2]]', '0,1,[["impute"]]']:
        invalid.append(f'F["fit_clipped"]([["x"],[1]],["x"],[],{args})')
    for i, limits in enumerate([b"8 2", b"2 3", b"0", b"1 NaN"]):
        (folder / f"broken{i}.hjf").write_bytes(fixture(3, b'bucket 1 1\n"x"\n0 1 0 1 ' + limits + b'\n'))
        invalid.append(f'F["load"]("broken{i}.hjf")')
    for i, tail in enumerate([b'1 1\n"A"\n"A"\n', b'0 2\n"A"\n"A"\n', b'0 -1\n',
                              b'0 200001\n', b'0 1\n', b'0 0\n']):
        (folder / f"invalid{i}.hjf").write_bytes(fixture(2, b'bucket 1 0\n"c"\n0 ' + tail))
        invalid.append(f'F["load"]("invalid{i}.hjf")')
    for limits in ["0,1", "1,0", "200001,1", "1,32769", "1.5,1", "1,true"]:
        invalid.append(f'F["fit_limited"]([["c"],["A"]],[],["c"],"mean",true,"bucket",{limits})')
    invalid += [
        'F["input_report"](m,[["x","city","k"]])',
        'F["input_report"](m,[["city","x","k"],["A","bad",7]])',
        'F["input_report"](m,[["city","x","k"],[[],"1",7]])',
        'F["load"](".")',
        'F["fit"]([["x"],["' + '1'*4097 + '"]],["x"],[])',
        'F["fit"]([],[],[])',
        'F["fit"]([["x"]],["x"],[])',
        'F["fit"]([["x","x"],[1,2]],["x"],[])',
        'F["fit"]([["x"],[1]],["x"],["x"])',
        'F["fit"]([["x","target"],[1,2]],["x"],[])',
        'F["fit"]([["x"],[1]],["z"],[])',
        'F["fit"]([["x"],[""]],["x"],[])',
        'F["fit"]([["x"],["1junk"]],["x"],[])',
        'F["fit"]([["x"],["NaN"]],["x"],[])',
        'F["fit"]([["x"],["1e999"]],["x"],[])',
        'F["fit"]([["x"],[true]],["x"],[])',
        'F["fit"]([["x"],[[1]]],[],["x"])',
        'F["fit_with"]([["x"],[1]],["x"],[],"bad",true,"bucket")',
        'F["fit_with"]([["x"],[1]],["x"],[],"mean",1,"bucket")',
        'F["fit_with"]([["x"],[1]],["x"],[],"mean",true,"bad")',
        'F["transform"](m,[["x","city","k"],[1,"A",7]])',
        'F["validate"](m,[["city","x","other"]])',
        'F["validate"](m,[["city","x","k","extra"]])',
        'F["transform"](m,[["city","x"]])',
        'F["transform"](m,[["city","x","k"],["A",1]])',
        'F["transform"](m,[["city","x","k"],["A",1,7],["A","bad",7]])',
    ]
    check("reject", 'var m=F["load"]("model.hjf")\n' +
          "\n".join(f'print(is_null({expr}))' for expr in invalid), ["真"] * len(invalid))

    if os.environ.get("HAJIMU_ONNX"):
        onnx = Path(os.environ["HAJIMU_ONNX"]).resolve()
        pair = onnx.parent / "examples/pair.onnx"
        check("onnx", f'取り込む "{onnx.as_posix()}" として P\nvar sessionHandle=P["load_model"]("{pair.as_posix()}")\n' + '''
var prep=F["fit"]([["a","b"],[1,4],[3,8]],["b","a"],[])
var dataRows=F["transform"](prep,[["a","b"],[1,4],[5,6],[null,8]])
print(dataRows)
var outputRows=P["run_batch"](sessionHandle,[["x",dataRows],["y",[[1,3],[0,0],[1,1]]]],"sum",2)
print(outputRows)
print(F["inverse_transform"](prep,outputRows))
var clipped=F["fit_clipped"]([["a","b"],[1,4],[3,8]],["b","a"],[],0,1,[["scaling","minmax"]])
var batchRows=F["transform"](clipped,[["a","b"],[1,4],[5,6],[null,8]])
var productRows=P["run_batch"](sessionHandle,[["x",batchRows],["y",[[1,1],[1,1],[1,1]]]],"product",2)
print(F["inverse_transform"](clipped,productRows))
print(P["class_labels"](P["softmax_rows"](productRows),["B","A"],0.6))
print(F["release"](clipped))
print(P["close"](sessionHandle))
print(F["release"](prep))
''', ["[[-1, -1], [0, 3], [1, 0]]", "[[0, 2], [0, 3], [2, 1]]",
      "[[a, b], [4, 6], [5, 6], [3, 10]]", "[[a, b], [1, 4], [3, 6], [2, 8]]",
      "[null, A, B]", "真", "真", "真"])

    if os.environ.get("HAJIMU_NN"):
        nn = Path(os.environ["HAJIMU_NN"]).resolve()
        check("nn", f'取り込む "{nn.as_posix()}" として N\n' + '''
var trainRows=[["x","c"],[1,"A"],[2,"A"],[3,"B"],[4,"B"]]
var prep=F["fit"](trainRows,["x"],["c"])
var xtrain=F["transform"](prep,trainRows)
var net=N["fit_classifier"](xtrain,[0,0,1,1],[["epochs",2]])
var xtest=F["transform"](prep,[["x","c"],[5,"C"],[null,"A"]])
print(len(N["predict"](net,xtest)))
print(N["release"](net))
print(F["release"](prep))
''', ["2", "真", "真"])
