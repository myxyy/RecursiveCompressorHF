# StackedAssoc

[実装](__init__.py) · [実験コード](../../exp/stacked_assoc/) · [層数別の結果](../../doc/experiments/stacked-assoc-20261217/README.md)

時間方向の情報伝達を連想記憶だけで行う因果的な言語モデル。1層は独立マルチヘッド連想記憶とSwiGLUによるFFNで構成する。各層が別々の記憶を持つ。[IndependentAssoc](../independent_assoc/README.md) の読み書き関数と設定を再利用し、LogKVブロック、過去のKV列、因果畳み込みは構築しない。

```python
import torch
from models.phase_logkv import configuration
from models.stacked_assoc import StackedAssoc

model = StackedAssoc(configuration("contextual", 64), depth=4, heads=4).eval()
with torch.inference_mode():
    log = []
    logits, state = model.step(torch.tensor([[1, 3, 8, 24, 5, 2]]), diag=log)
    next_logits, state = model.predict(torch.tensor([6]), state)
    update, read = log[0]  # [batch, time, heads, slots]

copy_model = StackedAssoc(configuration("margin", 10), depth=4, heads=4, sync=True)
```

## 層の計算

埋め込みを $x^{(1)}$ とし、各層で以下を計算する。正規化はRMSNorm、残差は幅96、FFNの中間幅は192。

$$
z^{(l)}=\mathrm{Norm}_1^{(l)}(x^{(l)}),\qquad
y^{(l)}=x^{(l)}+\mathrm{Memory}^{(l)}(z^{(l)}),\qquad
x^{(l+1)}=y^{(l)}+\mathrm{FFN}^{(l)}(\mathrm{Norm}_2^{(l)}(y^{(l)})).
$$

各ヘッドのクエリ、値、書き込みゲート、位置の進行量に同じ層の $z_t^{(l)}$ を渡す。第1層では同じ記号の進行量はいつも同じ。第2層以降では過去の記憶の読み出しが下位層から渡るので、同じ入力記号でも進行量・アドレス・書き込み内容が文脈によって変わり得る。

各ヘッドは3動作（書き込み・読み出し・停止）のsoftmaxから0.08を引き、負値をゼロにして再正規化する。書き込み位置は現在の進行量を加え、読み出し位置は加える前のものを使う。直前のクエリで書き込み先を、現在のクエリで読み出し先を選ぶ。内容と位相を組み合わせる。停止時も、十分に強い内容スコアは書き込みを許す。

スロット $j$ の更新係数を $u_{t,j}$、値を $v_t$ とすると、層・ヘッドごとに

$$
M_{t,j}=(1-u_{t,j})M_{t-1,j}+u_{t,j}v_t
$$

を並列スキャンで計算する。読み出すのは更新前の $M_{t-1}$。読み出しは32スロット、書き込みは上位4個に限定する。上位層が下位層の時系列を受け取った時点で、その層の全時刻の進行量をまとめて計算できる。層は順に処理する。ルーティングと移動量の補助損失は各層で算出し、層平均を交差エントロピーに係数0.01で加える。

## ストリーミング状態

`state` は層ごとの「記憶スロット、直前のクエリ、位置関連の状態」のタプル。各層で4ヘッド、総キー幅・総値幅が各32の場合、1系列あたりの要素数は次の通り。

| 項目 | 同期なし | 同期あり |
|---|---:|---:|
| スロットの値 | 1,024 | 1,024 |
| 直前のクエリ | 32 | 32 |
| 位置・同期用 | 8 | 16 |
| 層あたりの合計 | 1,064 | 1,072 |

同期ありでは書き込み位置、読み書き位置の差、直前の移動2成分をヘッドごとに保持する。同期なしは書き込み位置・読み出し位置を保持する。層数 $L$ に対して状態量は $O(L)$、層数固定で系列長に対して $O(1)$。FP32で8層のとき、1系列あたり同期なし34,048バイト、同期あり34,304バイト。重み、学習時の活性、入力チャンクの作業領域、診断ログは含めていない。
