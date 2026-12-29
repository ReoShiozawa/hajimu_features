"""Run native API checks in isolated Hajimu processes."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
runtime = Path(sys.argv[1]).resolve()
plugin = root / "hajimu_features.hjp"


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

    invalid = [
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
