# LogKV の寄与を調べるための比較モデル

[実験と集計](../../doc/experiments/ablate-logkv-20261216/README.md) ・ [経路の切り替え](__init__.py) ・ [局所注意と現在位置だけの変換](local.py) ・ [SyncLogKV](../sync_logkv/README.md)

PhaseLogKV および SyncLogKV の2層を対象に、どの時間方向の経路を残すかを指定する。比較では各回に親モデルを新たに読み込み、`restrict(model, mode)` でそのインスタンスだけを書き換える。既存の学習済みファイルは更新しない。

| mode | 上位の圧縮KV | 非圧縮の過去KV | 因果畳み込み | 現在の V・ゲート・O | FFN |
|---|---|---|---|---|---|
| full | 有 | 有 | 有 | 有 | 有 |
| local | 無 | 有 | 有 | 有 | 有 |
| self | 無 | 無 | 有 | 有 | 有 |
| point | 無 | 無 | 無 | 有 | 有 |
| ffn | 無 | 無 | 無 | 無 | 有 |
| bare | 無 | 無 | 無 | 無 | 無 |

- `local` は位置を4個ずつ区切り、同じ区画内の過去0〜3個と現在だけでsoftmaxを取り直す。幅4のスライディングウィンドウとは参照先が異なる。畳み込みは区画をまたぐ。圧縮器にパラメータがないため full と全学習テンソルが揃う。
- `self` はAttentionの入力を作る因果畳み込みに過去情報が残る。`point` ではその畳み込みも除く。各ブロックの計算は正規化後の入力 $u$ に対する $W_o((W_v u)\odot\sigma(W_g u+b_g))$ の残差加算と、SwiGLU FFNの残差加算になる。Q/K、softmax、過去KV、時系列畳み込みは不要。追加した連想記憶内のスロットAttentionはすべての比較で別に存在する。
- `first` と `second` は指定した層だけで元の畳み込みと LogKV 注意を保ち、もう一方は FFN だけにする。`norecall` は全ブロックを保ちスロット値を射影する行列だけをゼロにする。動作を第2層へ伝える経路も同期ゲートも保つ。この3条件は推論時の介入に使用する。
- 残差経路、入力埋め込み、出力正規化・語彙射影は全条件で共通。`bare` にも連想記憶のクエリ、学習可能なスロットキー、書き込みゲート、位置制御、2層目への動作信号がある。

## 利用例

学習済みの SyncLogKV から現在位置の変換とFFNを残したモデルを作り、前半の記憶を後半に渡す。

```python
import torch
from exp.sync_logkv.train import ROOT, load
from models.ablate_logkv import restrict

source, _ = load(ROOT / "margin-visible-0/final.pt")
model = restrict(source, "point").eval()
with torch.inference_mode():
    _, state = model.step(torch.tensor([[1, 0, 2, 0, 3]]))
    y, state = model.step(torch.tensor([[9, 9, 9, 9]]), state)
    print(y[0, 1:].argmax(-1).tolist())
```

同じ構成を最初から学習した重みは次の方法で読み込む。

```python
from exp.ablate_logkv.train import ROOT, restore

model = restore(ROOT / "selective-point-0" / "sync")
```

構成を切り替える場合は新しいキャッシュから開始する。点ごとの変換だけを使う `point`、`ffn`、`bare` のモデル状態は、32スロット、前回のクエリ、位置と動作を合わせた1系列1,060要素で固定。幅96のこの設定ではFP32で4,240バイト。自動微分を止めた逐次推論時のテンソルの論理サイズで、重みや作業領域を含まない。LogKV の階層を外す結果、推論状態は系列長に対して定数になる。
