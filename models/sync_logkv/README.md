# SyncLogKV

[実装](modeling.py) ・ [連続 Selective Copying の結果と再現手順](../../doc/experiments/sync-logkv-20261216/README.md) ・ [元の PhaseLogKV](../phase_logkv/README.md)

PhaseLogKV の読み出し位置を、学習したタイミングで書き込み位置に同期する。最終候補は `margin` の読み出しと、待機をまたいで動作を保持する `skip_idle=True`、動作の切り替わりを第2層に伝える `visible=True` の組み合わせ。32個のスロットと内容による連想記憶をそのまま利用する。入力はトークン列と前回の状態だけで、同期位置の教師、トークン ID による分岐、依頼の境界ラベルは使わない。

## 動かし方

新しい重みで開始するときは次のように構成する。

```python
import torch
from models.phase_logkv import configuration
from models.sync_logkv import SyncLogKV

model = SyncLogKV(configuration("margin", 10), skip_idle=True, visible=True)
x = torch.randint(10, (2, 64))
y = torch.randint(10, x.shape)  # 出力位置に合わせた教師。無視する位置には -100
loss = model(x, labels=y).loss
loss.backward()
```

実験では単発課題の重みから追加学習した。[学習コード](../../exp/sync_logkv/train.py) は新しいパラメータをゼロで初期化し、各更新後に同期行列の各成分を [0, 1] に射影する。以下は学習済みの1本を分割推論する例。分割を依頼の境界に合わせる必要はない。

```python
import torch
from exp.sync_logkv.train import ROOT, load
from exp.sync_logkv.task import make_series, score_series

model, meta = load(ROOT / "margin-visible-0/final.pt")
lengths, horizons = [10, 10], [128, 128]
x, y = make_series(lengths, horizons, 8, torch.Generator().manual_seed(42))
with torch.inference_mode():
    state, pieces = None, []
    for part in x.split(83, dim=1):
        logits, state = model.step(part, state)
        pieces.append(logits.argmax(-1))
stats = score_series(torch.cat(pieces, 1), y, lengths, horizons)
print(stats["exact"].all(1).sum().item(), "/", len(x))
```

## 位置の同期

書き込み位置を $W$、読み出し位置を $R$、進行量を $w,r$、待機を $s=1-w-r$ とする。進行量は元のモデルと同じく、入力埋め込みに線形層、softmax、閾値処理、再正規化を適用して得る。ゲート強度 $g_t$ は 0 から 1 までの連続値をとる。

$$
W_t=W_{t-1}+w_t,\qquad
R_t=(1-g_t)R_{t-1}+g_t W_{t-1}+r_t.
$$

時刻 $t$ の読み出し中心は $R_{t-1}$、書き込み中心は $W_t$。その時刻の読み出しまで遡って変更しない。$g_t=1$ のとき、読み出し位置の基準を今回書き込む直前の位置に合わせる。記憶内容や LogKV の状態をリセットする操作はない。

例えば数字10個を記憶し、マーカー11個で最初の回答を終えると $(W,R)=(10,11)$ になる。次の書き込みで $w=1,r=0,g=1$ なら更新後は $(11,10)$。新しい数字の書き込み先は11で、次の最初のマーカーで10を通過し、採点対象の最初の桁では11を参照できる。前の回答が途中で打ち切られて $R=3$ だった場合にも同じ位置から再開できる。

## 同期するタイミングの学習

基本形は $a_t=(w_t,r_t,s_t)$ とゼロ初期化した $3\times3$ の行列 $G$ を使う。$g_t=\mathrm{clip}(a_{t-1}^\top G a_t,0,1)$ で、先頭の前動作はゼロとする。通常の連続課題で読み出しから待機へ移ると同期するようになった。回答中の一時停止で位置を失うため、次の構成も用意した。

### 待機中の保持

`skip_idle=True` では $v_t=(w_t,r_t)$ として、直近の動作を表す2次元の状態 $h$ を加える。

$$
h_t=s_t h_{t-1}+v_t,\qquad h_0=0,\qquad
g_t=\mathrm{clip}(h_{t-1}^{\top}Gv_t,0,1).
$$

$G$ は $2\times2$。待機中は $v_t=0$ なので $h$ を保持し、同期しない。進行量が中間値の場合は動作も混合される。最終候補の全4 seedが、行と列をともに書く・読むの順に取って次の値を学習した。

$$
G=\begin{pmatrix}0&0\\1&0\end{pmatrix}.
$$

この値はコピー課題での観測結果。初期化や推論コードで特定の遷移を選ぶ処理はない。

### 第2層への動作情報

休止後に読み出し先が正しくても、新規回答の最初のマーカーと、再開した直後のマーカーでは要求される出力が異なる。`visible=True` ではゲートに使う4通りの動作の組み合わせを第2層にも伝える。$E$ はゼロ初期化した $4\times96$ の学習可能な行列。

$$
z_t=\operatorname{vec}(h_{t-1} v_t^\top) E.
$$

$z_t$ を連想記憶から読み出した射影後のベクトルに加算し、第2層の入力に渡す。同期ゲートと合わせて388パラメータ増える。第2層には絶対位置や正解位置を渡さない。動作を観測できるのは第2層であり、進行量を決める層が出力を見て修正する経路はない。

## 並列化と状態

差 $D_t=R_t-W_t$ は次式で計算できる。

$$
D_t=(1-g_t)D_{t-1}+r_t-w_t.
$$

$h$ と $D$ はそれぞれアフィン変換の並列累積計算で求める。スロット値にも同じ [prefix](../soft_logkv/modeling.py) を用いる。逐次推論では $W$ のみを32で折り返し、符号付きの差 $D$ を保つ。両者を独立に折り返して補間すると、周回境界でチャンクの切り方に依存する。$D$ は大きくなり得るため、極端に長い未同期区間では浮動小数点精度にも注意が必要。

`step` の記憶状態は `(memory, previous_query, (W, D, history))`。最終候補の記憶部分は1系列あたり $32\times32+32+1+1+2=1060$ 要素。LogKV本体を含む推論状態は系列長に対して $O(\log L)$。学習時はスロット更新に $O(BLSd_v)$ の中間テンソルを使う。旧モデルの推論キャッシュと互換性はない。

## 適用範囲

この実験の入力は語彙10の合成記号で、出力は同じ位置のラベルに合わせる。言語モデルで次トークンを予測する場合は呼び出し側で教師を1位置シフトする。現状の進行量は同一トークンに対して常に同じ値をとる。文脈に応じた動作の切り替え、生成した出力を履歴に含めたときの安定性、自然言語で内容に基づく読み出しを維持できるかは未検証。
