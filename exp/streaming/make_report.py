"""Write comparison tables from completed, audited numeric artifacts."""
import argparse
import json
import shutil
import statistics
from pathlib import Path

from .summarize import window_metrics


def percent(value):
    return '—' if value is None else f'{100*value:.3f}%'


def metrics(report,task,arch,checkpoint,mode,start,end):
    cells=[c for c in report['cells'] if (c['task'],c['arch'],c['checkpoint'],c['mode'])==(task,arch,checkpoint,mode)]
    assert len(cells)==3
    windows=[w for c in cells for w in c['audit']['windows'] if start<w['end_position']<=end]
    return window_metrics(task,windows,mode)


def render(report,domain):
    assert report['complete'] and report['actual_cells']==report['expected_cells']==72
    assert domain['complete'] and len(domain['rows'])==48
    for row in domain['rows']:
        trained=next(t for t in report['training'] if (t['task'],t['arch'],t['seed'])==(row['task'],row['arch'],row['seed']))
        assert row['checkpoint_sha256']==trained['checkpoints'][row['checkpoint']]['file_sha256']
    lines=['# PCFG / SET・GET 実験結果', '',
           '12学習、72評価条件を検証済み。各表は3学習seed・各4系列の件数を合算した値。',
           f'重みが同一の条件を共有した実評価は{len({c["source"] for c in report["cells"]})}本。',
           '同一重みのbest/finalは評価を共有しており、独立した追加試行とは数えない。', '',
           '学習最大長は2048 token。初期は0〜2048、終盤は32768〜65536 token。',
           'モデルは各1,481,984パラメータ。TransformerはConv4/gateを共通に持つ全Attention + RoPE(theta=10000)、LogKVは標準設定。', '']
    lines.extend(['## 学習コスト', '',
                  'RTX 3090を6台使用。下表は1学習あたりの実測範囲（3 seed）。評価時間は含まない。', '',
                  '| 課題 | モデル | 8000 stepの所要時間 | GPU割当ピーク |',
                  '|---|---|---:|---:|'])
    for task in ('pcfg','dialogue'):
        for arch in ('transformer','logkv'):
            runs=[t for t in report['training'] if (t['task'],t['arch'])==(task,arch)]
            minutes=[t['seconds']/60 for t in runs]
            peak=max(t['peak_cuda_bytes'] for t in runs)/2**30
            lines.append(f'| {task} | {arch} | {min(minutes):.2f}–{max(minutes):.2f} 分 | {peak:.2f} GiB |')
    lines.extend(['', '各学習は約1.20〜1.23億入力token。対話の損失はassistant出力に限定する。GPU割当量はPyTorchの計測値で、予約メモリやプロセス全体の常駐量とは異なる。', ''])
    for checkpoint in ('final','best'):
        lines.extend([f'## {checkpoint}: PCFG', '',
                      '| モデル | 正解履歴: 初期の文法外確率 | 正解履歴: 終盤の文法外確率 | 自己生成: 初期の文成立率 | 自己生成: 終盤の文成立率 |',
                      '|---|---:|---:|---:|---:|'])
        for arch in ('transformer','logkv'):
            gold=[metrics(report,'pcfg',arch,checkpoint,'gold',a,b) for a,b in [(0,2048),(32768,65536)]]
            free=[metrics(report,'pcfg',arch,checkpoint,'free',a,b) for a,b in [(0,2048),(32768,65536)]]
            lines.append(f'| {arch} | {percent(gold[0]["illegal_probability"])} | {percent(gold[1]["illegal_probability"])} | '
                         f'{percent(free[0]["valid_sentence_rate"])} ({free[0]["valid_sentence_count"]}/{free[0]["sentence_count"]}) | '
                         f'{percent(free[1]["valid_sentence_rate"])} ({free[1]["valid_sentence_count"]}/{free[1]["sentence_count"]}) |')
        lines.extend(['',f'## {checkpoint}: SET / GET','',
                      '| モデル | 2048 token検証のGET値正答率 | 正解履歴: 終盤のGET完全一致 | 自己生成: 初期のGET完全一致 | 自己生成: 終盤のGET完全一致 |',
                      '|---|---:|---:|---:|---:|'])
        for arch in ('transformer','logkv'):
            rows=[r for r in domain['rows'] if (r['task'],r['arch'],r['checkpoint'],r['length'])==('dialogue',arch,checkpoint,2048)]
            assert len(rows)==3
            value_correct=sum(r['get_correct'] for r in rows);n=sum(r['get_count'] for r in rows)
            gold=metrics(report,'dialogue',arch,checkpoint,'gold',32768,65536)
            free=[metrics(report,'dialogue',arch,checkpoint,'free',a,b) for a,b in [(0,2048),(32768,65536)]]
            lines.append(f'| {arch} | {percent(value_correct/n)} ({value_correct}/{n}) | {percent(gold["get_accuracy"])} | '
                         f'{percent(free[0]["get_accuracy"])} | {percent(free[1]["get_accuracy"])} ({free[1]["correct"]}/{free[1]["questions"]}) |')
        lines.extend(['', 'GET値正答率は固定検証データ32系列/seedでのteacher forcing。長時間側のGET完全一致は値とEOTの両方を要求する。', '',
                      f'## {checkpoint}: 誤り注入後の終盤', '',
                      '| モデル | PCFG文成立率: free → corrupt | GET完全一致: free → corrupt |',
                      '|---|---:|---:|'])
        for arch in ('transformer','logkv'):
            p=[metrics(report,'pcfg',arch,checkpoint,m,32768,65536) for m in ('free','corrupt')]
            d=[metrics(report,'dialogue',arch,checkpoint,m,32768,65536) for m in ('free','corrupt')]
            lines.append(f'| {arch} | {percent(p[0]["valid_sentence_rate"])} → {percent(p[1]["valid_sentence_rate"])} | '
                         f'{percent(d[0]["get_accuracy"])} → {percent(d[1]["get_accuracy"])} |')
        lines.extend(['', 'PCFGは4096位置に未学習の不正文法記号63を1個挿入。対話は4096 token以降最初のGETに誤った値を1個挿入。',
                      '終盤の率だけで回復時間や全ての誤りへの頑健性を保証しない。', '',
                      f'![{checkpoint} curves]({checkpoint}-curves.png)', ''])
    lines.extend(['## 証拠と解釈範囲', '',
                  '- `results.json`: 全学習と全条件の監査結果、1024 tokenごとの再集計。',
                  '- `metrics.csv`: 各seedの全区間・0〜4k・32k〜64kの値。上の表の初期区間は学習範囲の0〜2k。',
                  '- `in-domain.json`: GET値の正答率をOK/EOTから分離した48検証条件。',
                  '- 曲線の帯は3学習seedの最小〜最大であり、信頼区間ではない。',
                  '- 表は件数を合算した比率、曲線は各seedの比率の算術平均。文数が異なるPCFGでは両者の値は一致しない。',
                  '- 同じ4つのuser/oracle seedを条件間で共有している。3学習seed×4系列を、12種類の独立した入力系列とは扱わない。',
                  '- PCFG文成立率の分母はENDまで出力した文。未完文はこの分母に含めず、`unfinished_sentence_max`を別途記録している。',
                  '- gold条件の文成立率は正解入力の性質なので、モデル品質の比較に用いない。',
                  '- 対話は16 tokenで回答を打ち切る。打ち切りと外部挿入EOTは全件記録する。',
                  '- 正答数や文成立率は生tokenから独立に再集計する。NLL・文法外確率は評価時logitの記録で、再監査では有限性と範囲を確認する。',
                  '- 深さ4の文法、16個の変数という有限状態の課題。任意の深さ・無限個の事実の記憶や自然言語性能は検証していない。',
                  '- 2048から64kへの長さ外挿と、RoPEを含む今回のモデル・学習条件での比較。Transformer一般、LogKV一般の限界とは断定しない。', ''])
    return '\n'.join(lines)


def render_diagnostics(recovery,diversity):
    assert recovery['complete'] and diversity['complete']
    lines=['', '## 反復と回復の追加確認', '']
    for checkpoint in ('final','best'):
        lines.extend([f'### {checkpoint}: PCFG自己生成の多様性（終盤32k）','',
                      '| モデル | 4-gram distinct比率の平均 | unigram entropy平均(bit) | 周期ループのある系列 | 最大周期反復長 |',
                      '|---|---:|---:|---:|---:|'])
        oracle=next(r for r in diversity['rows'] if r['checkpoint']==checkpoint and r['mode']=='gold')
        for name in ('oracle','transformer','logkv'):
            rows=[oracle] if name=='oracle' else [r for r in diversity['rows'] if
                  (r['arch'],r['checkpoint'],r['mode'])==(name,checkpoint,'free')]
            replicas=[r for row in rows for r in row['replicas']]
            windows=[w for r in replicas for w in r['windows'] if w['end_position']>32768]
            distinct=statistics.mean(w['distinct_4'] for w in windows)
            entropy=statistics.mean(w['entropy_bits'] for w in windows)
            loops=sum(r['late_periodic']['span']>0 for r in replicas)
            longest=max(r['late_periodic']['span'] for r in replicas)
            lines.append(f'| {name} | {distinct:.4f} | {entropy:.3f} | {loops}/{len(replicas)} | {longest} token |')
        lines.extend(['', '多様性は各系列の4k窓ごとに計算。周期ループは周期1〜16で8回以上連続するもの。oracleは正解生成器の4系列で、別モデルの出力ではない。', '',
                      f'### {checkpoint}: 注入後の最初の正しい文', '',
                      '| モデル | 注入前の生成履歴がcontrolと同一 | 正しい文を再び完成した系列 | 到達した系列の所要token中央値 | 未到達 |',
                      '|---|---:|---:|---:|---:|'])
        for arch in ('transformer','logkv'):
            events=[e for r in recovery['rows'] if (r['task'],r['arch'],r['checkpoint'])==('pcfg',arch,checkpoint) for e in r['events']]
            observed=[e['tokens_until_valid_end'] for e in events if not e['censored']]
            median=statistics.median(observed) if observed else '—'
            lines.append(f'| {arch} | {sum(e["paired_prefix_equal"] for e in events)}/{len(events)} | {len(observed)}/{len(events)} | {median} | {len(events)-len(observed)} |')
        lines.extend(['', '中央値は未到達の系列を除いた条件付きの値。1文が正しく完成することと、その後も安定し続けることは別。', '',
                      'この表は注入前から不正文だった系列を含む。下の「注入直前の状態を条件にした確認」を参照する。', '',
                      f'### {checkpoint}: 誤った対話回答の後の再質問', '',
                      '| モデル | 同一履歴かつcontrolの注入対象回答が正しい系列 | 上書き前に同じキーを再質問 | corruptで正答 | controlで正答 |',
                      '|---|---:|---:|---:|---:|'])
        tested_total=0
        for arch in ('transformer','logkv'):
            events=[e for r in recovery['rows'] if (r['task'],r['arch'],r['checkpoint'])==('dialogue',arch,checkpoint) for e in r['events']]
            eligible=[e for e in events if e['paired_prefix_equal'] and e['control_full_answer_correct']]
            tested=[e for e in eligible if e['outcome']=='requeried_before_overwrite']
            tested_total+=len(tested)
            lines.append(f'| {arch} | {len(eligible)}/{len(events)} | {len(tested)} | {sum(e["answer_correct"] for e in tested)} | {sum(bool(e["control_answer_correct"]) for e in tested)} |')
        lines.extend(['', '新しいSETで正解を再提示してからの正答を回復とは数えない。注入前から回答できていない系列も、この比較から除く。試行数が少なく、全般的な回復能力の推定には不足する。', ''])
        if tested_total==0:
            lines.extend(['**有効な再質問が0件のため、この条件から対話の誤り回復能力は判定できない。**', ''])
    return '\n'.join(lines)


def render_cohorts(cohorts):
    assert cohorts['complete'] and len(cohorts['rows'])==4
    lines=['', '## 注入直前の状態を条件にした確認', '',
           'PCFGでは、controlと同じ履歴で、注入前のprefixが合法、かつcontrolの次tokenも合法な系列だけを選ぶ。', '',
           '| checkpoint | モデル | 対象系列 | 正しい文を再び完成 | 所要token中央値 | 同系列のcontrol中央値 |',
           '|---|---|---:|---:|---:|---:|']
    for row in cohorts['rows']:
        median='—' if row['median'] is None else str(row['median'])
        control='—' if row['control_median'] is None else str(row['control_median'])
        lines.append(f'| {row["checkpoint"]} | {row["arch"]} | {row["eligible"]}/{len(row["events"])} | '
                     f'{row["reached"]} | {median} | {control} |')
    if all(not event['prefix_parseable'] for row in cohorts['rows'] if row['arch']=='transformer' for event in row['events']):
        lines.extend(['', '今回Transformerは注入直前ですでに全系列が不正文で、正常状態からの単発誤り回復を比較する対象がない。'])
    lines.extend(['', '最初の正しい文の完成を測ったものであり、その後の安定性を保証しない。',
                  '生の系列別記録は`pcfg-injection-cohort.json`に保存した。', ''])
    return '\n'.join(lines)


def render_distances(distances):
    assert distances['complete'] and len(distances['rows'])==36
    lines=['', '## 対話の総履歴長とSETからの距離', '',
           '距離は最後のユーザーSET prompt末尾から現在のGET prompt先頭まで。正しいassistant回答では距離をリセットしない。',
           '以下はfinalモデルのGET完全一致率。各セルは正答数/質問数を3 seed・4系列で合算した値。', '']
    for mode in ('gold','free'):
        lines.extend([f'### {mode}', '',
                      '| モデル | 総履歴の区間 | SET距離 ≤64 | 65〜256 | 257〜1024 | >1024 |',
                      '|---|---|---:|---:|---:|---:|'])
        for arch in ('transformer','logkv'):
            rows=[r for r in distances['rows'] if (r['arch'],r['checkpoint'],r['mode'])==(arch,'final',mode)]
            for region,label in [('early','0〜2k'),('late','32k〜64k')]:
                values=[]
                for bucket in ('64','256','1024','larger'):
                    groups=[g for row in rows for g in row['groups'] if (g['region'],g['distance_bucket'])==(region,bucket)]
                    n=sum(g['questions'] for g in groups);correct=sum(g['correct'] for g in groups)
                    values.append(f'{percent(correct/n) if n else "—"} ({correct}/{n})')
                lines.append(f'| {arch} | {label} | '+' | '.join(values)+' |')
        lines.append('')
    reference=[r['distance_distribution']['late'] for r in distances['rows'] if
               (r['arch'],r['checkpoint'],r['mode'])==('transformer','final','gold')]
    within=sum(r['within_1024'] for r in reference);count=sum(r['count'] for r in reference)
    mean=sum(r['mean']*r['count'] for r in reference)/count
    lines.extend([f'正解履歴条件の終盤では、最後のSETからの距離は平均{mean:.1f} token、1024 token以内の質問が{percent(within/count)}。',
                  '長い総履歴でも、ほとんどの質問は直近のSETを参照する。これは古い事実を一度だけ提示して64k先で取り出す課題ではない。', ''])
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--in-domain',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--recovery',type=Path,required=True)
    parser.add_argument('--diversity',type=Path,required=True)
    parser.add_argument('--distances',type=Path,required=True)
    parser.add_argument('--pcfg-cohort',type=Path,required=True)
    args=parser.parse_args()
    report=json.loads(args.results.read_text());domain=json.loads(args.in_domain.read_text())
    text=(render(report,domain)+render_diagnostics(json.loads(args.recovery.read_text()),json.loads(args.diversity.read_text()))
          +render_cohorts(json.loads(args.pcfg_cohort.read_text()))
          +render_distances(json.loads(args.distances.read_text())))
    args.output.write_text(text)
    destination=args.output.parent/'in-domain.json'
    if args.in_domain.resolve()!=destination.resolve():
        shutil.copy2(args.in_domain,destination)


if __name__=='__main__':
    main()
