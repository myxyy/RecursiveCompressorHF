# TraceLogKV

[初回の混合学習](../../doc/experiments/trace-logkv-20261216/README.md) ・ [順序記憶を外した再学習と PCFG の評価](../../doc/experiments/trace-assoc-20261216/README.md)

`models.logkv.attention.LogKVBlock` を使う因果モデル。先頭層の Conv4 と Q/K/V の入力に、連想記憶とオプションの順序記憶の読み出しを加える。記憶から出力への経路は必ず LogKV attention を通る。`models/logkv` 側への登録や変更は不要。

## 連想記憶だけを使う場合

```python
from models.trace_logkv import TraceConfig, TraceLogKV

model = TraceLogKV(TraceConfig(vocab_size=64, window=0))
```

`window=0` では順序履歴、相対位置の重み、順序履歴用の射影、頻度判定をすべて省く。`fit_clock` は呼ばない。学習 CLI では `--no-order` を指定する。学習条件 `joint` は従来の 3 課題、`joint4` は PCFG を含む 4 課題。対応する学習済みモデルの例は `/mnt/raid0/RecursiveCompressor/experiments/trace-assoc-20261216/assoc-joint4-0/final.pt`。

連想記憶は、過去の隣接対 `(k, v)` のうち現在の記号と同じバケットに属する `k` の後続記号を直近 32 件まで読む。各 `v` の埋め込みから書き込みゲート `g(v)` を学習し、古い順に `m ← (1−g(v))m + g(v)V(v)` とした結果を使う。バケット内の新旧は区別する。逐次推論で保持する追加状態は既定の 64 バケットで 64×32 個の後続記号と、次の対を作るための 1 個のバケット ID。LogKV 本体を含む逐次状態の空間計算量は系列長に対して O(log L)。

## 保存したモデルでの推論

設定はチェックポイントから復元する。以下は既定の順序記憶あり (`window=16`) の例。

```python
import torch
from models.trace_logkv import TraceConfig, TraceLogKV

saved = torch.load(
    "/mnt/raid0/RecursiveCompressor/experiments/trace-logkv-20261216/joint-0/final.pt",
    map_location="cpu", weights_only=True,
)
model = TraceLogKV(TraceConfig(**saved["meta"]["config"]))
model.load_state_dict(saved["model"])
model.eval()
x = torch.tensor([[3, 1, 4, 1, 5, 8, 2, 6, 5, 3] + [0] * 4096 + [9] * 11])
with torch.inference_mode():
    _, state = model.step(x[:, :-11])
    logits, state = model.step(x[:, -11:], state)
    print(logits[0, -10:].argmax(-1).tolist())
```

- `model(input_ids, labels=None)` は `.logits` と `.loss` を返す。ラベルは位置合わせ済みで `-100` を無視する。次トークン学習のシフトはデータ側で行う。
- `step(ids, hidden=None)` は [B,T]、`predict(ids, hidden=None)` は [B] の整数 ID を受け取り、logits と新しい状態を返す。独立した系列に移る時に状態を初期化する。パディングマスクには対応していない。
- 順序記憶ありでスクラッチ学習する場合は `model.fit_clock(counts)` に学習入力だけから集計した語彙別出現回数を渡す。省略すると全記号で順序履歴が進む。判定は buffer として重みに保存される。評価時に再推定しない。
- 順序履歴は直近 16 イベント、後続記号の履歴は 64 バケット × 32 件。キーは token ID の剰余で決める。語彙が 64 を超えると衝突し得る。状態は生の記号 ID を含む。履歴全体の復元や任意数の記号の保持は保証しない。
