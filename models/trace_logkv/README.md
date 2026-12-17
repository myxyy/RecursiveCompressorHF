# TraceLogKV

[実験条件・結果と再現手順](../../doc/experiments/trace-logkv-20261216/README.md)

`models.logkv.attention.LogKVBlock` を使う因果モデル。先頭層の Conv4 と Q/K/V の入力に、2 種類の有限履歴の読み出しを加える。出力への経路は必ず LogKV attention を通る。`models/logkv` 側への登録や変更は不要。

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
- スクラッチ学習では `model.fit_clock(counts)` に学習入力だけから集計した語彙別出現回数を渡す。省略すると全記号で順序履歴が進む。判定は buffer として重みに保存される。評価時に再推定しない。
- 順序履歴は直近 16 イベント、後続記号の履歴は 64 バケット × 32 件。キーは token ID の剰余で決める。語彙が 64 を超えると衝突し得る。状態は生の記号 ID を含む。履歴全体の復元や任意数の記号の保持は保証しない。
