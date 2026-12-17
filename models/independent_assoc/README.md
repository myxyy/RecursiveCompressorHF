# IndependentAssoc

[モデル実装](__init__.py) · [学習と評価](../../exp/independent_assoc/) · [実験結果](../../doc/experiments/independent-assoc-20261217/README.md)

[MultiHeadAssoc](../multihead_assoc/README.md) の各連想記憶ヘッドに、独立した位置の進め方と同期ゲートを持たせた。LogKVの構造はそのまま使う。

```python
import torch
from models.independent_assoc import IndependentAssoc
from models.phase_logkv import configuration

model = IndependentAssoc(configuration("contextual", 64), heads=2).eval()
with torch.inference_mode():
    logits, state = model.step(torch.tensor([[1, 3, 8, 24, 5, 2]]))
    next_logits, state = model.predict(torch.tensor([6]), state)

copy_model = IndependentAssoc(configuration("margin", 10), heads=4, sync=True)
```

## ヘッドごとの読み書き

各ヘッド $h$ は同じ入力埋め込み $z_t$ を、それぞれの線形層で書き込み、読み出し、停止の3動作に変換する。3動作の中で正規化し、小さな確率を切り捨てて再び正規化する。

$$
p_{t,h}=\operatorname{softmax}(A_h z_t+b_h),\qquad
(w,r,s)_{t,h}=\frac{[p_{t,h}-c]_+}{\sum_{a=1}^3[p_{t,h,a}-c]_+}.
$$

同じトークンを入力しても、第1ヘッドは書き込み位置を進め、第2ヘッドは停止できる。動作を決める入力はそのトークンの埋め込みなので、同じヘッドの中で同じ記号の進行量は一定。内容によるアドレス選択と書き込み強度には文脈付きの表現を使う。停止中でも、内容スコアが十分高ければ書き込みは起こり得る。

各ヘッドは次の状態とパラメータを独立に持つ。

- 書き込み位置と読み出し位置。書き込みは当該トークンの移動後、読み出しは移動前の位置で更新前のスロットを参照する。移動予算の超過もヘッド別に計算してから平均する。
- 内容と位置の競合を調整する `phase_mix`。停止中に内容スコアで書き込みを許す閾値にも使う。
- 文脈から作るクエリ、学習可能なキー、値、書き込みゲート、32個のスロット。読み出しは全スロット、書き込みは上位4個を使い、ヘッドごとに正規化する。
- 同期ありの場合は $2\times2$ の遷移行列と動作信号用の射影。停止を挟んでも直前の移動を保持する。同期ゲートはヘッドごとに直前と現在の移動から決まる。[既存の同期計算](../sync_logkv/modeling.py)を各ヘッドに適用する。

ヘッドごとに読み出した値を連結して出力に射影し、同期ありの場合は動作信号の平均を加える。埋め込み、LogKV、最終的な出力先は共通。同期なしの時系列計算は全ヘッドをまとめて実行し、同期ありでは位置計算だけをヘッド別に呼ぶ。

## 規模と比較条件

幅96のモデルでは、同じヘッド数の共有版に対し、動作の線形層と位置の重みによって $292(H-1)$ パラメータ増える。同期ありでは遷移行列と動作信号の射影を含めて $680(H-1)$ 増える。

推論時の連想記憶は、値1,024要素、直前のクエリ32要素、位置関連が同期なしで $2H$、同期ありで $4H$ 要素。同期時は書き込み位置だけを32で折り返し、読み書き位置の差と直前の移動2成分を保持する。ヘッド数固定で連想記憶の保持量は一定、LogKVを含めると系列長に対して対数オーダー。学習時の中間テンソルや全トークンの診断記録は含めていない。

[実験用の初期化](../../exp/independent_assoc/factory.py)では前回の共有版から動作の重みと位置の重みを各ヘッドに複製し、その後は独立に更新する。比較実験で使った重みの再現にはこの初期化を使う。

設定ファイルの `config.independent` は、PhaseLogKVで「動くか」と「方向」を別の確率に分解するための既存フラグ。この実験では3動作のsoftmaxを使うため false のまま。ヘッドごとの独立性は `IndependentAssoc` が実装する。
