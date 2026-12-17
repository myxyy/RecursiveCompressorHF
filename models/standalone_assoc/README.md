# 連想記憶を単体で使う比較モデル

[評価結果](../../doc/experiments/standalone-assoc-20261217/README.md) ・ [実装](__init__.py) ・ [学習](../../exp/standalone_assoc/train.py)

[PhaseLogKV](../phase_logkv/modeling.py) の `contextual` を新規に作り、[比較用の経路選択](../ablate_logkv/README.md) を適用する。元のモデル定義・重みファイルはそのまま使える。`configure` は渡したインスタンスの層を交換するので、比較ごとに新しく作る。

```python
import torch
from models.phase_logkv import PhaseLogKV, configuration
from models.standalone_assoc import configure

torch.manual_seed(0)
model = configure(PhaseLogKV(configuration("contextual", 256)), "point").eval()
with torch.inference_mode():
    logits, state = model.step(torch.tensor([[65, 66, 67]]))
    more, state = model.step(torch.tensor([[68, 69]]), state)
```

## 「単体」の定義

`point` は、時間方向の依存が32スロットの連想記憶だけを通る。各位置で独立に作用するゲート付き射影とFFNを前後に残す。2層とも過去KVと因果畳み込みを使わない。最初の層を通った特徴からクエリと書き込みゲートを作り、入力埋め込みから値と位置の進行量を計算する。1つ前のクエリで上位4スロットに書き込み、現在のクエリで更新前の全スロットを読み出す。内容によるスコアに学習した位相の提案も加える。各値は32次元。推論状態はスロット・直前のクエリ・2つの位相の合計1,058要素で、系列長に依存しない。学習中の並列スキャンが確保する作業領域は別途必要になる。

| モード | 追加・省略した経路 |
|---|---|
| bare | point からゲート付き射影とFFNも除く。埋め込み・連想記憶・残差・出力正規化・語彙射影が残る |
| content | point の位相を除く。書き込み量は sigmoid ゲート、アドレスは内容スコアだけで決める。状態はスロットと直前のクエリ |
| relay | point に読み出し履歴専用の短い因果フィルタを加える。288パラメータ、追加状態は3×96要素 |
| self | point の各層に幅4の深さ方向の因果畳み込みを戻す。畳み込みだけでも現在を含む最大7位置が見える |
| local | self に長さ4の同一区画内の過去KV参照を戻す |
| full | 通常の階層型LogKVと畳み込みを併用 |
| point_no / self_no / full_no | 該当構成から連想記憶のパラメータ・状態・補助損失をすべて除く |

`content` は共通の計算を再利用するため、内部で位置を計算して破棄する。位置はスコアに入らず、進行量の係数を常に1にする。位相パラメータ・移動量の罰則・停止時の書き込み補正は使わない。初期の前クエリはゼロで、第1トークンにも通常のゲートが働く。従来の mild とは値の射影元や残差経路が異なる。

## 読み出しを後続位置に渡す診断

`relay` で、連想記憶の出力射影直後を $r_t$ とする。各チャネルで次を計算し、第2層への入力に加える。

$$
r'_t = r_t + a_1 \odot r_{t-1} + a_2 \odot r_{t-2} + a_3 \odot r_{t-3}.
$$

係数はすべてゼロ初期化。過去の $r$ を3個保存し、系列先頭の不足分をゼロとする。元のトークン、正解、操作の種別、回答位置をフィルタに与えない。3つの係数を独立に学習するため、どの遅延を必要としたかを推論時に切り分けられる。追加の時間方向の経路があるので単体の成績とは別に集計した。

`aligned` と `aligned_content` は [学習用のラベル変更](../../exp/standalone_assoc/train.py) で、それぞれ point と content の構造をそのまま使う。GET キーの位置で分類するための診断専用で、通常の対話モデルには使わない。
