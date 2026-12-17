# SoftLogKV

[実験結果と再現手順](../../doc/experiments/soft-logkv-20261216/README.md) ・ [実装](modeling.py) ・ [学習と評価](../../exp/soft_logkv/)

2 層の LogKV に、学習可能なスロットを持つ連想記憶を 1 つ加えたモデル。トークン ID によるアドレス指定、頻度に基づく選別、順序記憶、タスク別のルールは使わない。既存の LogKVBlock をインポートして使う。

## 読み書き

スロット数は既定で 32。学習可能なキー $K_i$ と値の次元は各 32。入力を RMSNorm で正規化した $z_t$ から、書き込みクエリ $w_t$、読み出しクエリ $r_t$、値 $v_t$ をそれぞれ線形射影する。ゲートはバイアスを −2 で初期化したスカラー。スロット方向の softmax を使う。

$$
u_{ti}=\sigma(W_g z_t+b)\,\mathrm{softmax}_i(w_t^\top K_i/\sqrt{d_k})
$$

$$
p_{ti}=\mathrm{softmax}_i(r_t^\top(K_i+D_{t-1,i})/\sqrt{d_k}),\qquad
o_t=W_o\sum_i p_{ti}M_{t-1,i}
$$

$$
M_{ti}=(1-u_{ti})M_{t-1,i}+u_{ti}v_t,\qquad
D_{ti}=(1-u_{ti})D_{t-1,i}+u_{ti}W_k z_t
$$

初期状態はゼロ。同一時刻では更新前の記憶を読む。出力 $o_t$ は指定された層の Conv4 の入力に加算する。

| SoftConfig | 動作 |
|---|---|
| `placement="first"` | 入力埋め込みを使い、第 1 層に加算 |
| `placement="token"` | 入力埋め込みを使い、第 2 層に加算 |
| `placement="context"` | 第 1 層の同時刻の出力を使い、第 2 層に加算 |
| `topk=0` / `topk=4` | すべての書き込み候補を使うか、上位 4 件の内部で softmax を取る。読み出しは常に全スロット |
| `dynamic=True` | 読み出しに動的なキー成分 $D$ を使う。既定では $D$ の計算と保存を省略 |
| `previous=True` | 書き込み先だけ $w_{t-1}$ で決定。値、ゲート、動的キーの更新内容は時刻 $t$ から計算。先頭の書き込みは無効 |
| `tied=True` | 読み書きのクエリ射影を共有 |
| `pilot_residual=True` | 前回の試作に合わせ、第 1 層は標準の LogKVBlock をそのまま使用。第 2 層に記憶を加える場合のみ対応 |

主比較では両層とも残差に Conv4 の前の $h$ を使う。FFN の直前は $h+\mathrm{Attn}(\mathrm{Norm}(\mathrm{Conv4}(h+o_t)))$ になる。記憶を加えない層は $o_t=0$。試作と揃えた比較では第 1 層の残差に $\mathrm{Conv4}(h)$ を使う。

## 計算量

書き込みの基準になる $K$ は学習中に更新され、系列の処理中は一定。各時刻の更新係数を先に計算できる。値と動的キーを連結し、アフィン変換の結合則を使って `prefix` で並列に計算する。ゲートと累積演算は BF16 autocast 下でも FP32 で扱う。書き込み先自体を動的キーに依存させるとこの計算法はそのまま使えない。

- 固定幅、固定スロット数なら、勾配を保持しない逐次推論時の追加状態は系列長に対して定数。32 スロット、FP32 で値は系列ごとに 4 KiB、動的キーも使う場合は計 8 KiB。`previous` はクエリ 1 個も保持する。LogKV の階層状態を含めると $O(\log L)$。
- 連想記憶の走査は長さ $L$、スロット数 $S$、保存幅 $d$ で 1 系列あたり $O(L S d)$ の仕事量、並列深さ $O(\log L)$。一括学習では全時刻の状態を展開するため、その一時領域も $O(L S d)$。Top-4 もテンソルは密なままで、ゼロ書き込みによる保持を検証する実装。
- `step` で系列を分割できる。`predict` は 1 トークン分の `step` を呼ぶ。返り値は logits と更新後の状態。独立な系列では状態を初期化する。

## 使用例

```python
import torch
from models.soft_logkv import SoftConfig, SoftLogKV

cfg = SoftConfig(vocab_size=64, placement="context", topk=4, dynamic=True)
model = SoftLogKV(cfg).eval()
ids = torch.tensor([[0, 1, 3, 8, 30, 5, 2]])
with torch.inference_mode():
    prefix_logits, state = model.step(ids[:, :-1])
    last_logits, state = model.predict(ids[:, -1], state)
    torch.testing.assert_close(last_logits, model(ids).logits[:, -1], atol=1e-5, rtol=1e-5)
```

保存済みの重みは `from exp.soft_logkv.train import load` の後に `model, meta = load(path_to_final_pt)` で取得できる。学習時の `labels` は入力と同じ長さで、予測位置に合わせて事前にシフトし、損失対象外には −100 を指定する。
