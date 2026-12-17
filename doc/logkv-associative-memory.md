# LogKVと連想記憶の実験ガイド

2026年12月16〜17日の実験を、モデルが変わった順にまとめた。各報告には学習条件、評価方法、seed別の記録と再現手順がある。

- **自然言語での効果**は[連想記憶単体と併用の比較](experiments/standalone-assoc-20261217/README.md)にまとめた。MiniPileの小規模な次バイト予測で、LogKVへの連想記憶の追加により2 seed平均の損失が2.907から2.832 bits/byteに下がった。
- **順序を保つ仕組み**は[位相によるアドレス指定](../models/phase_logkv/README.md)と[位置の同期](../models/sync_logkv/README.md)を参照。単発のコピー、複数問の連続、記憶する項目数の増加を分けて評価した。
- **LogKVを外した影響**は[経路ごとの比較](experiments/ablate-logkv-20261216/README.md)を参照。推論時だけ経路を切る条件と、最初から経路を除いて再学習する条件がある。

## 実験の流れ

| 段階 | 検証したこと | モデル | 学習・検証コード |
|---|---|---|---|
| [1. TraceLogKV](experiments/trace-logkv-20261216/README.md) | 順序記憶とトークンIDによる連想記憶を組み合わせ、コピー2課題とSET/GETを混合学習 | [TraceLogKV](../models/trace_logkv/) | [trace_logkv](../exp/trace_logkv/) |
| [2. 順序記憶の除去](experiments/trace-assoc-20261216/README.md) | 順序記憶を外して再学習し、PCFGを追加 | [TraceLogKV](../models/trace_logkv/) | [trace_logkv](../exp/trace_logkv/) |
| [3. 学習可能なスロット](experiments/soft-logkv-20261216/README.md) | 文脈表現による読み書きと、異なるキーの衝突 | [SoftLogKV](../models/soft_logkv/) | [soft_logkv](../exp/soft_logkv/) |
| [4. 衝突抑制](experiments/slot-balance-20261216/README.md) | スロットの利用分布を調整する補助損失と長期保持 | [BalancedLogKV](../models/slot_balance/) | [slot_balance](../exp/slot_balance/) |
| [5. 位相の導入](experiments/phase-logkv-20261216/README.md) | 同じスロットを内容と位置で参照する仕組み | [PhaseLogKV](../models/phase_logkv/) | [phase_logkv](../exp/phase_logkv/) |
| [6. 読み書き位置の同期](experiments/sync-logkv-20261216/README.md) | 連続する依頼、回答の休止や中断への対応 | [SyncLogKV](../models/sync_logkv/) | [sync_logkv](../exp/sync_logkv/) |
| [7. LogKVの寄与](experiments/ablate-logkv-20261216/README.md) | 過去KV、畳み込み、位置ごとの変換を個別に除く比較 | [比較モデル](../models/ablate_logkv/) | [ablate_logkv](../exp/ablate_logkv/) |
| [8. 連想記憶単体](experiments/standalone-assoc-20261217/README.md) | SET/GETの回答位置、PCFGの括弧間隔、MiniPileでの予測損失 | [単体と対照](../models/standalone_assoc/) | [standalone_assoc](../exp/standalone_assoc/) |

段階2ではLogKVを残したまま順序記憶を除いた。段階8の単体条件では過去KVと畳み込みも除き、過去から現在への情報経路を連想記憶に限定した。SET/GETの正解履歴と自己生成、PCFGの閉じ記号の種類と生成文の妥当性は、それぞれ異なる指標を使っている。

## 保存したソースの照合

`source.sha256` は各実験時点のファイルを対象とする。TraceLogKVの初回版と順序記憶を外した版は同じパスを使う。初回の版は、リポジトリのルートから次のコマンドで作業ツリーを変更せずに照合できる。

```bash
manifest=doc/experiments/trace-logkv-20261216/source.sha256
rev=$(git log -1 --format=%H --diff-filter=A -- "$manifest")
git show "$rev:$manifest" | while read -r expected path; do
  actual=$(git show "$rev:$path" | sha256sum | cut -d' ' -f1)
  test "$actual" = "$expected" || { echo "$path"; exit 1; }
done
```

図はGit LFSで管理する。重み、実験ごとの大きなログ、MiniPileの原文はリポジトリに含めていない。保存済みの重みを使う再評価には各報告に記載されたローカルの実験ディレクトリが必要になる。
