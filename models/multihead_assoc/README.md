# MultiHeadAssoc

[実装](__init__.py) ・ [学習と評価](../../exp/multihead_assoc/) ・ [比較結果](../../doc/experiments/multihead-assoc-20261217/README.md)

[PhaseLogKV](../phase_logkv/README.md) の連想記憶を、独立にアドレスを選べる複数のヘッドに分割した。LogKV側は従来の4ヘッドのまま。同期を使う場合は[SyncLogKV](../sync_logkv/README.md) の待機を飛ばす同期ゲートと動作埋め込みを使う。

```python
import torch
from models.multihead_assoc import MultiHeadAssoc
from models.phase_logkv import configuration

model = MultiHeadAssoc(configuration("contextual", 64), heads=2).eval()
with torch.inference_mode():
    logits, state = model.step(torch.tensor([[1, 3, 8, 24, 5, 2]]))
    next_logits, state = model.predict(torch.tensor([6]), state)

copy_model = MultiHeadAssoc(configuration("margin", 10), heads=4, sync=True)
```

## ヘッド間で分けるもの

各ヘッドは32個の学習可能なアドレスと、対応する32個の値を持つ。クエリ・アドレス・値の幅をそれぞれ $32/H$ にする。クエリと値の射影は入力の全96次元を見る。1つの大きな射影を出力次元で分けて同時に計算し、アドレスも同じ順で分ける。

| ヘッド数 H | 1ヘッドのキー・値の幅 | スロットに保持する値の合計 | 書き込みゲートの追加パラメータ |
|---:|---:|---:|---:|
| 1 | 32 | 1,024 | 0 |
| 2 | 16 | 1,024 | 97 |
| 4 | 8 | 1,024 | 291 |

各ヘッドについて、直前のクエリとキーの内積を $\sqrt{32/H}$ で割って書き込みの内容スコアを求める。位相スコアとの合成後、上位4スロットの中でsoftmaxを取る。書き込みゲートは各ヘッドに独立した線形層の行を割り当てた。現在のクエリでは更新前の32スロットを読み、全ヘッドの結果を結合して96次元へ射影する。分散と集中を促す補助損失は系列ごと・ヘッドごとに計算し、全体で平均する。

## 共有するもの

読み書き位置、位相の強さ、移動予算、同期ゲートと動作信号を共有する。全ヘッドが同じ位置を参照するように強制する処理はない。内容スコアが異なるので、同じタイミングでも読み書き先は分かれる。

状態のうち連想記憶は値1,024個、直前のクエリ32個、位置関連の値2個（同期ありは4個）を保持する。これは系列長に依存しない。LogKVを含む推論時の保持状態は系列長に対して対数オーダーのまま。各ヘッドで32個ずつスコアを作るため、学習時の作業領域と処理時間はヘッド数で変わる。

`step(..., diag=log)` に空のリストを渡すと、各位置の実効書き込み量と読み出し確率の組を [batch, time, heads, slots] で記録する。診断中はその分の追加メモリが必要になる。

実験では比較対象と同じ乱数初期値を[専用のファクトリ](../../exp/multihead_assoc/factory.py)で読み込み、1個のゲートから各ヘッドの初期値を複製した。ヘッドごとに別のパラメータとして更新する。上のコード例は新規インスタンスを作るためのもの。比較の再現には実験用の初期化を使う。
