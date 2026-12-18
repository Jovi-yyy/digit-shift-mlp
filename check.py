"""从预测文件独立核对指标，检查变换方向、梯度和报告中的案例。"""
from experiment import ROOT, DIRECTIONS, METRICS, POLICIES, dataset, views, initialize, loss_grad
import csv
import numpy as np
import sys
from pathlib import Path

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
x, y = dataset("tes")
tr, ty = dataset("tra")
test = np.zeros((1, 64))
test[0, 0] = 1
a = views(test)
assert a[1].sum() == a[3].sum() == 0 and a[2, 0, 1] == a[4, 0, 8] == 1
params = initialize(np.random.default_rng(71))
_, grads = loss_grad(tr[:16], ty[:16], params)
for w, g in zip(params, grads):
    idx = np.unravel_index(np.abs(g).argmax(), g.shape)
    old = w[idx]
    w[idx] = old + 1e-6
    plus = loss_grad(tr[:16], ty[:16], params)[0]
    w[idx] = old - 1e-6
    minus = loss_grad(tr[:16], ty[:16], params)[0]
    w[idx] = old
    np.testing.assert_allclose((plus-minus)/2e-6, g[idx], atol=1e-6)
print("零填充、平移方向和六组参数的梯度抽查通过。")


def read(name):
    with (out / (name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numbers(row):
    return np.array([float(row[k]) for k in METRICS])


preds = {}
for r in read("predictions"):
    key = (r["policy"], r["seed"])
    i = int(r["row"])-1
    assert int(r["true"]) == y[i]
    pred = preds.setdefault(key, np.full((len(y), 5), -1))
    assert (pred[i] == -1).all()
    pred[i] = [int(r[d]) for d in DIRECTIONS]
scores = {p: [] for p in POLICIES}
assert len(read("runs")) == len(preds)
for r in read("runs"):
    p, seed = r["policy"], r["seed"]
    arr = preds[p, seed]
    assert ((0 <= arr) & (arr < 10)).all()
    good = arr == y[:, None]
    values = 100*np.r_[good.mean(0), good[:, 1:3].mean(), good[:, 3:].mean(),
                       good[:, 1:].mean(), good.all(1).mean()]
    np.testing.assert_allclose(numbers(r), values)
    scores[p].append(values)
for r in read("summary"):
    a = scores[r["policy"]]
    actual = np.mean(a, 0) if r["stat"] == "mean" else np.std(a, 0, ddof=1)
    np.testing.assert_allclose(actual, numbers(r))
    if r["stat"] == "mean":
        print(r["policy"], "原图、水平、垂直、四向、五图全对 (%)", actual[[0,5,6,7,8]].round(2))
print("预测记录与统计结果一致。")
for (p, seed), arr in preds.items():
    print(p, seed, "第1行原图/右移、第525行原图/上移", arr[0,[0,2]], arr[524,[0,3]])
for digit in (0, 7, 8):
    subset = [a[y == digit, 1:] for (p, s), a in preds.items() if p == "four"]
    print("四向增强，数字", digit, "平移准确率 (%)", round(100*np.mean(np.array(subset)==digit), 2))

# 附加对照：只保留左右平移后都没有笔画损失的原图。
test_views = views(x)
intact = (test_views[1:3].sum(2) == x.sum(1)).all(0)
print("左右平移均未裁掉笔画的样本数", int(intact.sum()))
for policy in POLICIES:
    correct = np.array([pred[intact] == y[intact, None]
                        for (name, seed), pred in preds.items() if name == policy])
    print(policy, "无裁剪子集，原图 / 水平准确率 (%)",
          round(100*correct[:, :, 0].mean(), 2), round(100*correct[:, :, 1:3].mean(), 2))
