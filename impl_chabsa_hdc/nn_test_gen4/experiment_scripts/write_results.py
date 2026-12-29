import csv,re,statistics as st
from pathlib import Path
def load(name):return list(csv.DictReader(open(name+'.csv')))
rows=load('summary')
for r in rows:
 c=r['case']
 times=list(map(float,re.findall(r'49 steps - ([\d.]+)s',Path(c+'.log').read_text())))
 assert len(times)==1001
 r['approx_steps_s99']=round(sum(times[1:1+int(r['ep99'])]),1)
with open('summary.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
out=['''# 第4世代 Adam 試験結果

**次の比較基準には C（学習率 0.001、β₁ 0.9、β₂ 0.99）を推奨する。** A とほぼ同じ速度で訓練 accuracy が99%に達し、到達後の最大低下幅は1.833ポイントから0.044ポイントに縮小した。B でも大幅な急落は消えたが、99%到達が遅かった。

[実行条件](README.md) に従い、A〜F を順に実行。各1000エポック、各回49バッチ。全条件のトークン列の一致、198,923行、Adam 設定、計算精度、全294,000バッチの記録と更新回数の整合を確認した。各条件1回で、評価は訓練データに限る。

## 収束と安定性

精度は %、最大低下幅は99%到達後の過去最高からの差（ポイント）。秒数のうち99%到達は各エポックのログ表示を合算した概算。初期化・Epoch 0・チェックポイント保存などは含まない。学習全体は SR2000 の実測値。

| 試験 | 変更 | 99%到達 | 到達まで約何秒 | 最終精度 | 最終 loss | 最大低下幅 | 最終100回平均 | 同最低 | 学習全体（秒） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|''']
def table(*args):out.append('| '+' | '.join(map(str,args))+' |')
def f(x,n=3):return ('%.*f'%(n,float(x))) if x else '—'
for r,label in zip(rows,['基準','学習率 0.0005','β₂ 0.99','β₂ 0.9995','β₁ 0','FP32']):
 table(r['case'],label,r['ep99'],r['approx_steps_s99'],f(r['final']),f(r['loss'],6),f(r['maxdrop99']),f(r['avg100']),f(r['min100']),f(r['seconds'],1))
out.append('''
![全期間の訓練精度と loss](history.svg)

## 急落の周期

99%到達後に過去最高から閾値以上離れ、差が閾値未満に戻るまでを1件とした。下表の回数は順に0.5・1・2ポイント基準。その他の列は0.5ポイント基準で、間隔と回復はエポック単位。急落がない条件は周期を推定しない。

| 試験 | 回数 | 100回あたり | 平均間隔 | 中央値 | 範囲 | 平均実更新間隔 | 平均回復 |
|---|---|---:|---:|---:|---|---:|---:|''')
for r,v in zip(rows,load('intervals')[::3]):
 table(r['case'],' / '.join(r['count'+k] for k in ['0.5','1','2']),f(v['rate'],2),f(v['mean'],2),f(v['median'],1),v['min']+'〜'+v['max'] if v['min'] else '—',f(v['mean_updates'],1),f(v['mean_duration'],2))
out.append('''
99%初到達から共通の643エポックだけで比べても、A〜F の発生件数は順に13、0、0、8、15、13件。B と C の観察期間でも大幅な急落はなかった。E は一度に大きく崩れ、全期間での最大低下幅は19.615ポイントに達した。

![第201〜1000回の低下幅。縦軸は対数変換し、橙で谷を表示](drawdown.svg)

### 自己相関の照合

第201〜1000回の低下幅を10〜150回ずらし、重なる区間でピアソン相関を計算した。前半は201〜600回、後半は601〜1000回。各区間のピーク欄は「ずらした回数（相関）」を示す。

| 試験 | 全体ピーク | 前半ピーク | 後半ピーク | 48回 | 96回 | 144回 |
|---|---|---|---|---:|---:|---:|''')
for r,v in zip(rows,load('comparison')):
 t=load(r['case']+'/correlation')
 table(r['case'],r['lag']+'（'+f(r['corr'])+'）',*[v[k]+'（'+f(v[k+'_corr'])+'）' for k in ('early','late')],*[f(t[k-10]['full']) for k in (48,96,144)])
out.append('''
- **A と F** は発生間隔も相関ピークも約48回。F は損失スケーリングなし、更新スキップなしでも再現した。混合精度を周期発生の必須条件とする説明は支持されない。
- **D** は平均80.4回間隔で前後半の相関ピークも85〜86回。β₂ を大きくすると今回の低下は深くなり、間隔が延びた。C では0.5ポイント未満に収まった。β₂ の関与を示すが、周期の発生機構までは確定できない。
- **E** は間隔が17〜59回に散らばり、全体の最大相関は0.15。A と同程度の件数でも規則性は弱い。B・C は相関ピークだけで周期ありとは判定しない。

## Adam の内部状態

出力層の実更新量を更新前の重みのノルムで割った比率（%）。各エポック内のバッチ中央値を求め、0.5ポイント基準の各谷を中心にさらに中央値を取った。スキップ近接は谷の前後2回以内に1回以上の更新スキップがあった谷の数。

| 試験 | 5回前 | 2回前 | 谷 | 5回後 | スキップ近接 | 全スキップ |
|---|---:|---:|---:|---:|---:|---:|''')
for r,v in zip(rows,load('comparison')):
 table(r['case'],*[f(float(v['dense_2_relative'+k])*100) if v['dense_2_relative'+k] else '—' for k in ('-5','-2','0','5')],v['within2'],r['skips'])
out.append('''
A は谷の5回前から谷にかけて、出力層の勾配ノルムが0.075から0.207、一次モーメントのノルムが0.0147から0.0395に増加した。二次モーメントのノルムは5回前 2.97×10⁻⁵、谷 6.34×10⁻⁵、5回後 7.19×10⁻⁵。谷の後には実更新比率が下がった。これらは急落前後の観測であり、因果関係の特定には別 seed での再試験が必要。

## ローカル集計

[全体](./_data/summary.csv) ／ [閾値別集計](./_data/intervals.csv) ／ [急落区間](./_data/events.csv) ／ [内部状態比較](./_data/comparison.csv)

各条件の `_data/<試験記号>/` に history.csv、correlation.csv、SR2000/optimizer_stats.csv とモデルを保存した。履歴 CSV の accuracy は % 表記、元の metadata.json は0〜1。ログ・CSV・モデルは Git 管理外。''')
Path('../evaluation.md').write_text('\n'.join(out)+'\n')
