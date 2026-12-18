"""手写数字平移实验。只用 NumPy，训练与测试均可离线运行。"""
import argparse
import csv
import hashlib
from pathlib import Path
import platform
import numpy as np

ROOT = Path(__file__).resolve().parent
HASHES = {
    "tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
}
# 每行是原图、左、右、上、下五种输入的采样概率。
POLICIES = {"plain": [1, 0, 0, 0, 0],
            "horizontal": [.5, .25, .25, 0, 0],
            "four": [.5, .125, .125, .125, .125]}
DIRECTIONS = ["clean", "left", "right", "up", "down"]
METRICS = DIRECTIONS + ["horizontal_avg", "vertical_avg", "shift_avg", "all_five"]


def dataset(split):
    file = ROOT / "data" / ("optdigits." + split)
    if hashlib.sha256(file.read_bytes()).hexdigest() != HASHES[split]:
        raise ValueError(f"数据校验失败 {file}")
    raw = np.loadtxt(file, delimiter=",", dtype=int)
    assert raw.shape == (3823 if split == "tra" else 1797, 65)
    return raw[:, :64] / 16.0, raw[:, 64]


def views(x):
    """四周补零后取不同窗口，越界部分裁掉，避免循环移位。"""
    padded = np.pad(x.reshape(-1, 8, 8), ((0, 0), (1, 1), (1, 1)))
    offsets = [(1, 1), (1, 2), (1, 0), (2, 1), (0, 1)]
    return np.stack([padded[:, r:r+8, c:c+8].reshape(-1, 64)
                     for r, c in offsets])


def initialize(rng):
    params = []
    for n, m in [(64, 128), (128, 64), (64, 10)]:
        params.extend([rng.normal(size=(n, m)) * np.sqrt(2 / n), np.zeros(m)])
    return params


def forward(x, params):
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h1, h2, h2 @ w3 + b3


def loss_grad(x, y, params):
    h1, h2, scores = forward(x, params)
    # 减去行最大值，避免求指数时溢出。
    scores -= scores.max(axis=1, keepdims=True)
    prob = np.exp(scores)
    prob /= prob.sum(axis=1, keepdims=True)
    idx = np.arange(len(y))
    loss = -np.log(prob[idx, y]).mean()
    prob[idx, y] -= 1
    d3 = prob / len(y)
    d2 = (d3 @ params[4].T) * (h2 > 0)
    d1 = (d2 @ params[2].T) * (h1 > 0)
    return loss, [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)]


def train(xv, y, policy, seed, epochs):
    # 三个独立随机流使不同策略拥有完全相同的初始参数和每轮打乱顺序。
    init, order, aug = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    params = initialize(init)
    m = [np.zeros_like(w) for w in params]
    v = [np.zeros_like(w) for w in params]
    step, history = 0, []
    for epoch in range(epochs):
        ids = order.permutation(len(y))
        transform = aug.choice(5, size=len(y), p=POLICIES[policy])
        total = 0.
        for start in range(0, len(y), 128):
            i = ids[start:start+128]
            loss, grads = loss_grad(xv[transform[i], i], y[i], params)
            total += loss * len(i)
            step += 1
            # Adam，按全局更新次数校正一、二阶矩的初始偏差。
            for j, g in enumerate(grads):
                m[j] = .9 * m[j] + .1 * g
                v[j] = .999 * v[j] + .001 * g**2
                params[j] -= .002 * (m[j] / (1 - .9**step)) / (np.sqrt(v[j] / (1 - .999**step)) + 1e-8)
        history.append(total / len(y))
    return params, history


def measure(pred, y):
    correct = pred == y[None, :]
    acc = correct.mean(1)
    return 100 * np.r_[acc, acc[1:3].mean(), acc[3:5].mean(),
                       acc[1:].mean(), correct.all(0).mean()]


def save(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def run(out, seeds, epochs):
    out.mkdir(exist_ok=True, parents=True)
    x, y = dataset("tra")
    test, labels = dataset("tes")
    xv, tv = views(x), views(test)
    results, losses, summary, predictions = [], [], [], []
    print(platform.system(), platform.machine(), platform.python_version(), "NumPy", np.__version__)
    for policy in POLICIES:
        values = []
        for seed in seeds:
            model, history = train(xv, y, policy, seed, epochs)
            pred = np.stack([forward(part, model)[2].argmax(1) for part in tv])
            score = measure(pred, labels)
            values.append(score)
            results.append([policy, seed, *score])
            losses.extend([policy, seed, i+1, loss] for i, loss in enumerate(history))
            predictions.extend([policy, seed, i+1, labels[i], *row] for i, row in enumerate(pred.T))
            print(policy, seed, "原图 / 四向平均 / 五图全对", score[[0, -2, -1]].round(2), flush=True)
        summary.append([policy, "mean", *np.mean(values, axis=0)])
        if len(seeds) > 1:
            summary.append([policy, "sd", *np.std(values, axis=0, ddof=1)])
    save(out/"runs.csv", ["policy", "seed", *METRICS], results)
    save(out/"summary.csv", ["policy", "stat", *METRICS], summary)
    save(out/"loss.csv", ["policy", "seed", "epoch", "train_loss"], losses)
    save(out/"predictions.csv", ["policy", "seed", "row", "true", *DIRECTIONS], predictions)
    save(out/"ink.csv", ["direction", "loss_percent"],
         [[name, 100*(1-a.sum()/test.sum())] for name, a in zip(DIRECTIONS, tv)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("训练轮数须为正，种子不能重复。")
    run(args.out, args.seeds, args.epochs)
