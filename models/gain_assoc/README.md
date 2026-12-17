# GainAssoc

[実装](__init__.py) · [学習と検算](../../exp/gain_assoc/README.md) · [比較結果](../../doc/experiments/gain-assoc-20261217/README.md) · [固定強化の実装](../overwrite_assoc/README.md)

書き込み位置の進行量に応じて、**どれだけ強く書くか**と**どれだけ少数のスロットに集中させるか**を別々に学習する。4層の独立マルチヘッド連想記憶に、最大32個のスカラーを加えた。係数は学習後に固定される。各時点の進行量、ゲート、アドレスは各層に入る文脈で決まる。

## 更新式

層・ヘッド・時刻の添字を省く。$w$ は書き込み位置の進行量、$g$ は元のシグモイドゲート、$s_j$ は内容と位置から得たスロット $j$ の書き込みスコア。内容の一致度 $c$ と進行量から計算する活性度 $a=w+(1-w)c$ は [OverwriteMemory.forward](../overwrite_assoc/__init__.py) を使う。$w,g,c,a$ はすべて $[0,1]$ に入る。

$$
g' = g + (1-g)w\lambda,\qquad s'_j = (1+w\mu)s_j
$$

$$
q = \operatorname{softmax}(\operatorname{Top4Mask}(s')),\quad
u_j = a g' q_j,\qquad M'_{j}=(1-u_j)M_{j}+u_j V.
$$

- $\lambda\in[0,1]$ を大きくすると、$w$ が大きいときに既存のゲートを1に近づける。総書き込み量は $a g'$。
- $\mu\in[0,2]$ は書き込み先の集中度を調整する。正の倍率でスコアを拡大するため、同じ入力での順位を保ち、上位4個への配分を変える。強化してもスコアが同じなら均等配分になる。
- $w=0$ なら両方とも強化しない。内容一致による書き込みは残る。$\lambda=\mu=1$ なら前回の `motion`、両方0なら `control` と同じ式になる。
- 読み出しは更新直前の記憶に対して行う。層を重ねることで、下位層で読み出した情報を同じ時刻の上位層で利用できる。読み出しのスコアにこの係数を掛ける処理はない。

| mode | 強度 $\lambda$ | 集中度 $\mu$ | 4層4ヘッドでの追加重み |
|---|---|---|---:|
| `strength` | 各層・各ヘッド | 1固定 | 16 |
| `focus` | 1固定 | 各層・各ヘッド | 16 |
| `both` | 各層・各ヘッド | 各層・各ヘッド | 32 |
| `shared` | 各層 | 各層 | 8 |

`shared` でも記憶スロット・位置・読み書きの射影はヘッドごとに独立している。係数の共有は層内のみ。すべて1から学習し、強度は上限から始める。範囲外を順伝播で制限するとともに、各更新後に `model.project_gains()` を呼んでパラメータ自体も範囲内に戻す。実験では本体と同じ学習率を使い、係数に重み減衰を適用しない。

## 利用例

```python
import torch
from models.phase_logkv import configuration
from models.gain_assoc import GainAssoc

model = GainAssoc(configuration("contextual", 256), mode="both", guard=True).eval()
with torch.inference_mode():
    logits, state = model.step(torch.tensor([[65, 66, 67]]))
    next_logits, state = model.predict(torch.tensor([68]), state)
```

学習例は [train.py](../../exp/gain_assoc/train.py) を参照。コピーの同期ゲート付きモデルは `configuration("margin", 10)` と `sync=True` を使う。重みのロード時には訓練時の `mode`、同期の有無、丸め補正の設定を指定する。

## 長い系列での挙動

各スロットの更新は実数演算では $0\leq u_j\leq 1$ の凸結合であり、初期値とこれまでの候補値の最大ノルムが上限になる。有限の固定重みでは値の射影に入るRMSNormが候補値を有界に保つ。係数は直前のスロット値に依存せず、既存の並列スキャンを利用できる。

FP32では $1-u_j$ が1に丸められて微小な加算だけが残り得る。`guard=True` で係数の和が1を超えないように補正できる。演算の丸めや保持内容の劣化まで防ぐ保証はない。今回の学習・主評価は前回に合わせて既定の `guard=False` とした。

推論時の持ち越し状態は1系列当たり4層4ヘッドでFP32なら通常17,024バイト、同期あり17,152バイト。係数はモデル重みなので、持ち越し状態は増えない。層・ヘッド・スロット数と幅を固定すれば系列長に関して $O(1)$。訓練の中間値、重み、チャンクの作業領域を除く。
