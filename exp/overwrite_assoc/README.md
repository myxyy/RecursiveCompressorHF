# 上書き方式の比較を再現する

[モデル](../../models/overwrite_assoc/README.md) · [今回の結果](../../doc/experiments/overwrite-assoc-20261217/README.md)

リポジトリ直下から実行する。前回の [4層実験](../stacked_assoc/) とその依存先、合成課題ジェネレータ、MiniPileのArrowキャッシュを利用する。機械ごとの絶対パスは `factory.py` と `exp/standalone_assoc/bytes_data.py` を参照。重み・回答・原ログはリポジトリ外に置く。

## 保存済みデータの再検算

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
root=/mnt/raid0/RecursiveCompressor/experiments/overwrite-assoc-20261217
dest=$(mktemp -d)
.venv/bin/python -m pytest -q exp/overwrite_assoc
.venv/bin/python -m exp.overwrite_assoc.report --root "$root" --dest "$dest"
.venv/bin/python -m exp.overwrite_assoc.fork --root "$root" --verify "$dest"
.venv/bin/python -m exp.overwrite_assoc.verify_ablation --root "$root" --dest "$dest"
.venv/bin/python -m exp.overwrite_assoc.plot --dest "$dest"
```

`report` は初期値、追加学習元のSHA-256、入力・教師の累積ハッシュ、トークン数、保存予測、保留キーの対話記録、文書別損失、状態の統計を照合する。`--preview` は自己生成と数値安定性の集計を省く。主なJSONの各 `summary` と `runs` には学習段階ごとの集約値と各seedの結果がある。コピーは `sync`（従来の学習系列）と `reuse`（61更新目から4行ずつ連結）。ほかの課題は `phase`。学習中の行連結は段階名で制御し、評価中は同じデータを渡す。

比較の対照は `control`。同じ計算コードを使った現行方式の新規学習である。`base` の phase と sync は前回の4層実験の重みをそのまま読み出す参考値。前回の自己生成は重み・入力の識別子と保留キーの応答を照合して取り込む。`base` の reuse のみ前回の phase から新たに学習した。ほかの方式は [モデルの説明](../../models/overwrite_assoc/README.md) を参照。

## 学習からの実行

新しい出力先を使う。以下は同じルートに対し1ワーカーずつ割り振る例。1台でも順番に全件実行できる。デバイス割り当てはワーカーごとの環境変数で制御する。使用中のジョブはロックでスキップされ、完了条件を満たすまでワーカーは待機する。GPUを使う手順では上のCPU専用設定を解除する。

```bash
unset CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(mktemp -d /mnt/raid0/RecursiveCompressor/experiments/overwrite-replay-XXXXXXXX)
for gpu in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -u -m exp.overwrite_assoc.run --root "$root" > "$root/gpu-$gpu.log" 2>&1 &
done
wait
```

本実験は5方式と過去の重みを先行し、追加の現行方式の学習用ワーカーも起動した。配分や完了順は結果の集計に使わない。ワーカーは既存成果物をスキップする。中断された訓練の途中再開や上書きは行わない。学習の乱数seed、データ、初期値を合わせてもGPUでの丸めや演算順序により再学習の結果は変わり得る。

続いて補足実験を行い、上のCPU再集計へ進む。個別に実行するときは `--modes` に方式を指定できる。速度測定は同じGPUで他の計算がないときに行う。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m exp.overwrite_assoc.fork --root "$root"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m exp.overwrite_assoc.ablate --root "$root"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m exp.overwrite_assoc.bench --root "$root" --dest "$root"
```

- `fork` は同期の60更新目の重み・AdamW状態・乱数状態を保存して両方の学習に読み込む。通常と連結で61〜200更新を比較し、128問と中断混合32問の予測を別に保存する。
- `ablate` は各手法の学習済み重みに対する介入。追加消去と疎化3動作は各層で書き込み率を計算した後に保持率だけを $1-u$ に戻す。他の3方式は書き込み強化を解除する。後続の時刻と上位層で入力が変わるので、元の実行中の係数列を固定した評価とは異なる。SET/GETとPCFGは正解履歴、MiniPileは状態継続、連続コピーは128問で比較する。
- `stability` は主ワーカーが実行する。長い空白・乱数・同一記号について各更新の係数とスロット値を計測する。遅延読み出しは重みごとに固定の1系列。合成入力には教師付き正答率とは異なる数値確認用の列を含む。スロットの上限はバッチ・層・ヘッド・値の座標ごとに、開始時の全スロットと当該チャンクまでの候補値の絶対値最大を使う。
