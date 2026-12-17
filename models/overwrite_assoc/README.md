# OverwriteAssoc

[実装](__init__.py) · [実験コード](../../exp/overwrite_assoc/) · [比較結果](../../doc/experiments/overwrite-assoc-20261217/README.md) · [元の4層モデル](../stacked_assoc/README.md)

独立したマルチヘッド連想記憶とSwiGLUを積み重ねる。各層で、更新直前の記憶から読み出す。下位層が読み出した情報は同じ時刻に上位層で使える。全方式が同じ並列スキャン、読み出し、同期方式を使う。LogKVやタスク別キューを組み込んでいない。

```python
import torch
from models.phase_logkv import configuration
from models.overwrite_assoc import OverwriteAssoc

model = OverwriteAssoc(
    configuration("contextual", 64), depth=4, heads=4, mode="sparse", guard=True
).eval()
with torch.inference_mode():
    logits, state = model.step(torch.tensor([[1, 2, 3, 4]]))
    next_logits, state = model.predict(torch.tensor([5]), state)
```

コピーの追加学習では `configuration("margin", 10)` と `sync=True` を使う。モデルが持つ推論状態は1系列4層4ヘッドのFP32で、通常17,024バイト、同期あり17,152バイト。保存する値は各層の32スロット×4ヘッド×8次元、前のクエリ32次元、位置関連の8要素（同期あり16要素）。層数と幅を固定すると系列長に関して定数。モデル重み、訓練時の中間値、入力チャンクの作業領域を除く。

## 各方式の更新

層とヘッドの添字を省く。全方式で共通の更新式は

$$
M_{t,j}=k_{t,j} M_{t-1,j}+u_{t,j} V_t.
$$

$k$ が保持、$u$ が書き込み、残りの $1-k-u$ がゼロへの消去に相当する。直前のクエリによる内容スコアと、書き込み位置によるスコアを合わせたものを $s_j$ とする。$a_j$ は上位4スロットに限定した $s_j$ のsoftmax。移動ポリシーの書き込み進行量を $w$ とし、内容スコアによる補正 $f$ を使って $m=w+(1-w)f$ と置く。補正の計算と位置の進め方は従来どおり。$q_j=m a_j$ が各スロットに届く量。書き込み強度 $g=\sigma(Gz_t+b)$ は現在の層の正規化済み入力からヘッド別に計算する。

| mode | 更新式 |
|---|---|
| `base` | $u_j=q_jg,\; k_j=1-u_j$ |
| `motion` | 下記の強化で $c=w,\;\alpha=1$ |
| `replace` | $c=\sigma(Ez_t+b_e)$、ヘッド別に $\alpha$ を学習 |
| `hybrid` | $c=w\sigma(Ez_t+b_e)$、ヘッド別に $\alpha$ を学習 |
| `erase` | $u_j=q_jg,\; k_j=(1-u_j)(1-d_j)$ |
| `sparse` | 各スロットで保持・書き込み・消去の確率を疎化 |

**強化する3方式**では、書き込みスコアを $(1+\alpha c)s_j$ に、書き込み強度を $g+(1-g)c$ に変更してから `base` と同様に更新する。学習可能な $\alpha$ は $2\sigma(\theta)$ で初期値1。読み出しスコアは変更しない。

**追加消去**では $d_j=\max(0,q_j\sigma(Ez_t+b_e)-\tau)/(1-\tau)$。低い消去確率を厳密にゼロにする。書き込み強度に関係なく消去量を増やせる。通常のsigmoidのため、選択中のスロットへの書き込みは実数演算で必ずしも厳密なゼロにならない。両消去方式とも、アドレスと活性度 $q_j$ は書き込みと共有する。無関係のスロットを一律には消さない。

**疎化3動作**では $(p_k,p_w,p_e)=\operatorname{softmax}(0,Gz_t+b,Ez_t+b_e)$ をヘッドごとに計算し、選ばれなかった量を保持側に戻す。各スロットで

$$
r_j=(1-q_j+q_j p_k, q_j p_w,q_j p_e),\quad
r'_j=\frac{[r_j-\tau]_+}{\sum_i [r_{j,i}-\tau]_+}.
$$

$r'_j$ の先頭2成分が $k_j,u_j$ となる。各スロットへの割当後に疎化するので、選択されたスロットでも厳密な保持・消去・置換が可能。3動作を選ぶlogitはヘッド内で共有し、スロット別の違いは $q_j$ から生じる。

追加ゲート $E$ は全要素ゼロ、バイアスは−2で初期化した。両消去方式で $\tau=0.01$ を採用した。4スロットに分配した後に適用するため、移動ポリシーの閾値0.08よりも低くした。追加部分は4層で `erase` と `sparse` が1,552パラメータ、`replace` と `hybrid` が1,568パラメータ。強化も消去も同一スロットの直前値に依存しないため、既存のアフィン変換の並列スキャンが使える。

## 長時間推論での上限

全方式で実数演算では $0\le k,u,\ k+u\le1$。三角不等式より、任意のノルムに対して

$$
\|M_{t,j}\|\le\max(\|M_{0,j}\|,\max_{1\le s\le t}\|V_s\|).
$$

推論時の有限な固定重みに対し、$V=W_v\operatorname{RMSNorm}(x)$ の2ノルムは $\sqrt{d}\,\|W_v\|_2\|\gamma\|_\infty$ 以下。$d$ は入力幅、$\gamma$ はRMSNormの学習重み。従ってスロットの値にはトークン数に依存しない上限がある。これはスロットの有界性についての主張で、読み出しの正答率や他の状態の精度は別途検証する。

FP32では極小の $u$ に対して $1-u$ が1に丸められることがある。`guard=True` で、2係数の小さい方を、大きい方の1に対する補数以下に制限する。保持が1に丸められたときの微小な加算もゼロになる。演算結果全体の丸めやスキャンの結合順序による差は残る。比較実験では学習・主評価を既定の `guard=False` でそろえ、長時間試験に限り両方を評価した。モードとguard設定は重みファイル自体からは復元されないため、手動でロードするときは設定も指定する。
