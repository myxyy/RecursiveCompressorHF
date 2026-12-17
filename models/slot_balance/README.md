# BalancedLogKV

[実験と再現手順](../../doc/experiments/slot-balance-20261216/README.md) ・ [実装](modeling.py) ・ [学習コード](../../exp/slot_balance/train.py)

[SoftLogKV](../soft_logkv/README.md) の `tied4` に、スロット割り当ての学習を変える 3 つのスイッチを追加した。32 スロットを持つ単一ヘッドの連想記憶を第 2 層で使う。第 1 層の出力に同じ射影をかけ、書き込み先は前時刻、読み出し先は現在時刻のクエリから決める。値とゲートは現在時刻の出力から求める。全位置に同じ規則を適用し、モデルに SET/GET の記号やキーの位置は教えない。

## 使い方

```python
import torch
from models.slot_balance import BalancedConfig, BalancedLogKV

config = BalancedConfig(vocab_size=64, coefficient=0.01)
model = BalancedLogKV(config)
ids = torch.tensor([[0, 1, 3, 8, 30, 5, 2]])
labels = torch.tensor([[-100, -100, -100, -100, -100, -100, 6]])
fit = model(ids, labels=labels)
fit.loss.backward()

model.eval()
with torch.inference_mode():
    prefix, state = model.step(ids[:, :-1])
    logits, state = model.predict(ids[:, -1], state)
    torch.testing.assert_close(logits, model(ids).logits[:, -1], rtol=1e-5, atol=1e-5)
```

`labels` は各位置で予測する教師。損失対象外の位置は −100 にする。`fit.ce` は教師に対する CE、`fit.aux` は係数をかける前の補助損失（無効なら None）。学習済みモデルは `from exp.slot_balance.train import load` の後に `model, meta = load(path_to_final_pt)` で復元する。追加オプションをすべて既定値にすると構造は元の `tied4` と同じ。学習実験の初期値を再現するには `exp.slot_balance.train.make(variant, seed)` を使う。

## 補助損失

ゲートのスカラー出力を $g_t$、Top-4 を選ぶ前の全スロットに対する書き込み確率を $p_t$ とする。各系列の先頭は書き込みを行わないため除外する。系列内で $w_t=\mathrm{stopgrad}(g_t/\sum_s g_s)$ を作り、$\bar p=\sum_t w_t p_t$ とする。

$$
L = L_{\mathrm{CE}} + \lambda\,\mathbb E_{\mathrm{series}}
\left[\sum_t w_t H(p_t)-H(\bar p)\right]
$$

- `coefficient=0.01` で $\lambda=0.01$。第 1 項は 1 回の書き込みを集中させ、第 2 項は系列全体の割当先を分散させる。この組み合わせはゲートで重み付けした位置とスロットの相互情報量を最大化する。補助損失の値は負になり得る。
- `floor=8` では $H(\bar p)$ の代わりに $\min(H(\bar p),\log 8)$ を使う。有効スロット数 $\exp H(\bar p)$ が 8 を超えると分散を増やす項からの勾配は止まる。個々の分布を尖らせる項は残る。`floor=0` は上限なし。
- 追加探索の `sharp_weight=0.25` では、個別の分布を尖らせる条件付きエントロピー項だけを 4 分の 1 にする。既定値は 1。
- いずれも学習時に系列単位で計算する。ゲート自体に補助損失の勾配を返さない。前段の表現は共通のため、学習を通じてゲートの値が変わることはある。系列全体の統計を予測や推論の状態に渡す処理はない。

## 閾値と直交初期化

- `threshold=0.1` では上位 4 件の中で softmax を取った確率 $a_i$ に対して、$b_i=\max(a_i-0.1,0)$ とする。実効書き込み率は $u_i=g_t b_i/\sum_j b_j$。0.1 未満を削るとともに、残る確率の相対比も変える。閾値は $1/k$ 未満に制限し、分母がゼロになるのを防ぐ。最大スロットは同率を除き変わらない。ゲート総量も保存される。読み出しは常に全スロットを使う。
- `orthogonal=True` は学習開始時にスロットのキーを直交初期化する。各行のノルムは $\sqrt{d_k}$。他のパラメータの初期値を揃えるため、最後に直交化を行う。学習中の直交制約は設けていない。

固定スロット数での逐次推論では従来の `tied4` と同じ 32×32 の値と直前のクエリを追加保持する。LogKV を含む状態は系列長に対し $O(\log L)$。補助損失は推論時の計算を増やさない。閾値処理は Top-4 のみで行う。学習時はアフィン変換の並列走査で各時刻の全スロットの状態を展開し、その領域は系列長に比例する。
