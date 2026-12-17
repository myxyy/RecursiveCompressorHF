# PhaseLogKV

[実装](modeling.py) ・ [実験記録と限界](../../doc/experiments/phase-logkv-20261216/README.md) ・ [学習と検算](../../exp/phase_logkv/) ・ [ベースの mild](../slot_balance/README.md)

`mild` の連想記憶に、読み書きの進み方を学習する2個のスカラーを加えた。**内容と順序で同じ32スロットを使う。** 同じ入力記号が再び現れても、前回以降に進んだ量によって異なる場所を選べる。スロットの値は埋め込みの線形射影であり、数字列を保管する別バッファは持たない。

順序を表す帰納バイアスは明示的に設計した。2本の位置を前進させること、同じ円周を使うこと、書き込みを前進後、読み出しを前進前に置くことは設計上の選択である。どの入力でどちらをどれだけ進めるかは学習する。トークン ID との比較、最多記号の事前集計、マーカーの指定、コピー個数・空白長・タスク名の引き渡し、書き込み位置や読み出し位置の教師は使わない。学習後の動作はタスクごとに異なる。

## 使い方

`configuration("contextual", vocab_size)` で実験の最終候補を選ぶ。`PhaseConfig(vocab_size)` の既定値は初期の比較条件 `context` であり、実験結果を再現するには名前を指定する。

```python
import torch
from models.phase_logkv import PhaseLogKV, configuration

model = PhaseLogKV(configuration("contextual", 64))
x = torch.randint(64, (2, 96))
y = torch.randint(64, x.shape)  # 位置合わせ済みの教師。対象外は -100
result = model(x, labels=y)
result.loss.backward()

model.eval()
with torch.inference_mode():
    first, state = model.step(x[:, :95])
    last, state = model.predict(x[:, 95], state)
```

実験の初期値を揃える処理は [train.make](../../exp/phase_logkv/train.py) にある。学習した重みは同ファイルの `load(path_to_final_pt)` でモデルとメタデータを復元できる。診断用に `step(ids, state, diag=items)` とするとリストに実際の書き込み率と読み出し確率が入る。通常の推論ではリストを渡さない。

## contextual の計算

2層、幅96、4ヘッド、圧縮率4、因果畳み込みの幅4という LogKV の構成を維持した。入力埋め込みの RMSNorm 後の表現を $x_t$、第1層出力の RMSNorm 後の表現を $h_t$ とする。内容を使ったアドレスは前時刻のクエリで書き、現在のクエリで読む。クエリの射影と学習可能なスロットキー $K_i$ は共有する。

$$
q_t=W_q h_t,\quad C^w_{t,i}=q_{t-1}^\top K_i/\sqrt{32},
\quad C^r_{t,i}=q_t^\top K_i/\sqrt{32}.
$$

先頭の $q_0$ はゼロとする。初回から位置による書き込みが可能である。

### 位置の更新

各入力で書き込み・読み出し・待機の3成分を得る。バイアス初期値は $(1.4,0,0)$、重みの初期標準偏差は 0.005。閾値未満をゼロにして再正規化する。空白などの長い繰り返しで微小な増分が蓄積し続けることを防げる。

$$
p_t=\mathrm{softmax}(W_a x_t+b_a),\qquad
(w_t,r_t,s_t)=\frac{[p_t-0.08]_+}{\lVert[p_t-0.08]_+\rVert_1}.
$$

$S=32$ とし、書き込みは現在まで、読み出しは直前までの累積量で中心を決める。いずれも初期値はゼロ。2つの和は並列に計算でき、チャンク間では $S$ で割った余りを持ち越す。

$$
a_t=\sum_{j\le t}w_j,\qquad b_t=\sum_{j<t}r_j,\qquad
B_i(u)=-\min(24,2\,d_S(u,i)^2).
$$

$d_S$ は円周上の最短距離。スロット番号は $0,\ldots,S-1$。例えば書き込み側が1ずつ進むと中心は 1,2,3,… となる。読み出し側がそれまで停止していて、その後1ずつ進むと中心は 0,1,2,… となる。今回のコピー課題では最初のマーカーに対する出力が空白で、次の位置から答えるため、このタイミングが有利に働く。読み出し側は停止中も値を読み、$r_t$ は次の位置にだけ効く。

### 内容と位置の合成

初期値が $\log(0.9975/0.0025)$ の学習可能なスカラーを $\beta$ とする。内容と位置のそれぞれが強い候補を出せるよう、スロットごとに指数を足してから対数をとる。書き込みでは $u=a_t$、読み出しでは $u=b_t$ とする。

$$
L_i=\log\left(\exp C_i+\exp(\beta+B_i(u))\right).
$$

書き込みの上位4スロットで softmax をとった重みを $P^w$、全スロットでの読み出し確率を $P^r$ とする。内容の一致が強いと位置が止まっていても書ける。$\gamma_t$ は現在の文脈から計算するゲート。

$$
c_t=[\tanh(\max_i C^w_{t,i}-\beta)]_+,\qquad
\gamma_t=\sigma(W_g h_t+b_g),\qquad
U_{t,i}=P^w_{t,i}\,\gamma_t\left(w_t+(1-w_t)c_t\right).
$$

値は入力埋め込みから作る。更新前の状態から読み出すため、現在の記号を自分の記憶から参照する経路はない。

$$
V_t=W_v x_t,\quad M_{t,i}=(1-U_{t,i})M_{t-1,i}+U_{t,i}V_t,
\qquad R_t=W_o\sum_i P^r_{t,i}M_{t-1,i}.
$$

$R_t$ を第1層出力に加え、第2層の因果畳み込み・注意と残差の両方に渡す。状態更新は [SoftLogKV の prefix](../soft_logkv/modeling.py) を使用する。

### 学習損失

系列ごとの長さを $L$、$\pi_t=\mathrm{softmax}(C^w_t)$ とする。内容の補助損失は `mild` と同じで、先頭を除く $\gamma_t$ を勾配から切り離して正規化し、期待値の重みに使う。位置を混ぜる前のスコアだけにかける。さらに1系列で2本の位置が進む総量が $S$ を超えた分に罰則を付け、各系列の損失を平均する。

$$
\mathcal L = \mathrm{CE}
 +0.0025\,\mathbb E_\gamma H(\pi_t)
 -0.01\,H(\mathbb E_\gamma\pi_t)
 +\frac{0.1}{L}\left[\sum_t(w_t+r_t)-S\right]_+.
$$

最後の項は訓練時のソフトな制約である。推論で回数による停止は行わない。位置を頻繁に進める必要のある長い系列や複数の依頼を連続処理する場合に適するかは別に検証が必要である。

## 状態と計算量

追加学習パラメータは $96\times3+3+1=292$。記憶状態は系列ごとに $32\times32$ 個の値、直前の32次元クエリ、2個の位置。スロット数とモデル幅を固定すると記憶の状態は定数サイズ、LogKV 込みの逐次推論状態は系列長 $L$ に対して $O(\log L)$。1ステップの追加計算は全スロットに対するスコアと値の積に比例する。学習および一括処理の一時メモリには時間軸があり、記憶の走査に $O(BLSd_v)$ を使う。過去の状態や診断をリストに蓄積した場合はその分も必要になる。

## 比較条件

- `hybrid` は $h_t$ の代わりに $x_t$ からクエリとゲートを作る。その他は `contextual` と同じ。
- `direct` は入力埋め込みから全てを計算し、スコアを線形補間する。$\beta$ の sigmoid 初期値は0.9。内容一致による追加書き込みと移動量の罰則を使わず、書き込みの初期バイアスは0.5。`decouple` は読み出し結果を第2層の畳み込み入力だけに加える。`token` はさらに補助損失を合成後の書き込み分布にかける。
- `limit` は `direct` に移動量の罰則を加え、`push` はその書き込み初期バイアスを1.4に変更。`union` は `direct` に指数和による合成を導入し、`bound` はさらに移動量の罰則を加える。
- 残りの探索条件では入力の配置、閾値、位置の幅、移動確率と方向の分解、逆伝播だけに滑らかな確率を使う方法などを調べた。全設定は [configuration](modeling.py) と各試行のメタデータにある。

## 学習済みの重みを固定した推論時の調整

`contextual` の学習後、未学習の個数を試してから次の3条件を追加した。位置速度、書き込みゲート、モデルの全学習済みテンソルは同一。合成スコアを $L$、位置だけのスコアを $P=\beta+B$ とし、softmax の前に $L'=(1-\lambda)L+\lambda P$ で置き換える。

| 条件 | 書き込みの $\lambda$ | 読み出しの $\lambda$ |
|---|---:|---:|
| contextual | 0 | 0 |
| active | $w_t$ | $r_t$ |
| read | 0 | $r_t$ |
| margin | 0 | $[r_t-\max(w_t,s_t)]_+$ |

`active` は読み書きの両方で位置を優先する。連想記憶として確実に書きたい場所まで変わるため、SET/GET の性能に影響した。`read` は書き込みを元に戻す。`margin` は読み出しが他の2動作のどちらよりも優勢なときだけ、確信の度合いに応じて位置を優先する。どちらも同じ入力履歴に対する記憶状態は `contextual` と同じままである。生成記号を入力に戻す実験では履歴自体が変わり得る。

```python
from exp.phase_logkv.train import load
from models.phase_logkv import PhaseLogKV, configuration

base, meta = load("path/to/selective-contextual-0/final.pt")
model = PhaseLogKV(configuration("margin", base.config.vocab_size))
model.load_state_dict(base.state_dict(), strict=True)
model.eval()
```

比較用の派生チェックポイントは [intervene.py](../../exp/phase_logkv/intervene.py) で作成し、親のハッシュと全テンソルの一致を再検証できる。これらの条件では再学習していない。
