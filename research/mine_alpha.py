"""Offline price-volume alpha discovery on a partitioned Parquet panel.
Uses OSS Template IR and LocalBacktestAdapter's compile/validation; vector engine
for large frames, checked against OSS evaluator on an observed subset.
"""
from pathlib import Path
import argparse, sys, json, gc
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from generation_two.ir.template_ir import parse_fastexpr_to_ir, FieldRef, Literal
from generation_two.adapters.local import LocalBacktestAdapter, PanelDataset
from generation_two.adapters.alphalens_modify_adapter import AlphaLensModifyAdapter

def rank(x):
    count=x.count(axis=1)
    return ((x.rank(axis=1,method='average')-1).div((count-1).where(count>1),axis=0)).where(count.ne(1),.5,axis=0).where(x.notna())
def calc(node,F):
    if isinstance(node,FieldRef): return F[node.name]
    if isinstance(node,Literal): return node.value
    a=calc(node.args[0],F); op=node.op
    if op=='neg':return -a
    if op=='abs':return abs(a)
    if op=='log':return np.log(a.where(a>0))
    if op=='cs_rank':return rank(a)
    if op=='cs_zscore':return a.sub(a.mean(axis=1),axis=0).div(a.std(axis=1),axis=0)
    if op=='ts_delay':return a.shift(node.args[-1].value)
    if op=='ts_delta':return a-a.shift(node.args[-1].value)
    if op.startswith('ts_'):
        n=node.args[-1].value
        if op=='ts_corr':return a.rolling(n,min_periods=n).corr(calc(node.args[1],F))
        return getattr(a.rolling(n,min_periods=n),{'ts_mean':'mean','ts_std':'std','ts_sum':'sum','ts_min':'min','ts_max':'max'}[op])()
    b=calc(node.args[1],F)
    if op=='add':return a+b
    if op=='sub':return a-b
    if op=='mul':return a*b
    if op=='div':return a/b
    raise ValueError(op)

def stats(x):
    x=x.dropna()
    return dict(n=len(x),mean=float(x.mean()),ir=float(x.mean()/x.std()) if len(x)>1 and x.std()>0 else None,win=float((x>0).mean()))
def row_corr(a,b):
    x=a.to_numpy(dtype='float32'); z=b.to_numpy(dtype='float32')
    nx=np.isfinite(x).sum(axis=1,keepdims=True); nz=np.isfinite(z).sum(axis=1,keepdims=True)
    x=x-np.nansum(x,axis=1,keepdims=True)/np.maximum(nx,1); z=z-np.nansum(z,axis=1,keepdims=True)/np.maximum(nz,1)
    with np.errstate(invalid='ignore',divide='ignore'):
        c=np.nansum(x*z,axis=1)/np.sqrt(np.nansum(x*x,axis=1)*np.nansum(z*z,axis=1))
    return pd.Series(c,index=a.index)
def evaluate(s,y,y5,eligible):
    # RankIC: ranks computed on same pairwise valid universe.
    x=s.where(eligible & np.isfinite(s)); pair=x.notna() & y.notna()
    ri=rank(x.where(pair)); ry=rank(y.where(pair))
    ic=row_corr(ri,ry).where(pair.sum(axis=1)>=50)
    pair5=x.notna() & y5.notna()
    ic5=row_corr(rank(x.where(pair5)),rank(y5.where(pair5))).where(pair5.sum(axis=1)>=50)
    # stable weights from signal-time information, 50% long/50% short.
    r=rank(x); hi=r.ge(.8); lo=r.le(.2)
    w=hi.div(hi.sum(axis=1).replace(0,np.nan),axis=0)*.5-lo.div(lo.sum(axis=1).replace(0,np.nan),axis=0)*.5
    w=w.fillna(0)
    to=w.diff().abs().sum(axis=1); to.iloc[0]=w.iloc[0].abs().sum()
    pnl=(w*y.fillna(0)).sum(axis=1).where(ic.notna())
    miss=(w.abs()*y.isna()).sum(axis=1).where(ic.notna())
    q=[y.where(r.ge(i/5)&(r.lt((i+1)/5) if i<4 else r.le(1))).mean(axis=1) for i in range(5)]
    return pd.DataFrame({'ic':ic,'ic5':ic5,'pnl':pnl,'turnover':to,'missing_weight':miss,**{f'q{i+1}':v for i,v in enumerate(q)}})
def summarize(d, sign):
    i=d.ic*sign; p=d.pnl*sign; net=p-d.turnover*.001
    return {'ic':float(i.mean()),'icir':float(i.mean()/i.std()),'ic5':float((d.ic5*sign).mean()),'win':float((i.dropna()>0).mean()),'days':int(i.count()),'gross_sharpe':float(p.mean()/p.std()*np.sqrt(252)),'net_sharpe':float(net.mean()/net.std()*np.sqrt(252)),'gross_ann':float(252*p.mean()),'net_ann':float(252*net.mean()),'turnover':float(d.turnover.mean()),'missing_weight':float(d.missing_weight.mean()),'q_spread':float((d.q5-d.q1).mean()*sign)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);ap.add_argument('--expected',type=int,default=106);ap.add_argument('--partial',action='store_true');ap.add_argument('--quick',action='store_true');args=ap.parse_args()
    paths=sorted(Path(args.data).glob('*.parquet')); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if len(paths)!=args.expected and not args.partial:raise ValueError(f'incomplete data {len(paths)}/{args.expected}')
    import pyarrow.dataset as ds
    d=ds.dataset([str(p) for p in paths],format='parquet').to_table().to_pandas()
    d['date']=pd.to_datetime(d.date);d['symbol']=d.symbol.astype(str)
    d=d[d.symbol.str.fullmatch(r'(SH6\d{5}|SZ[03]\d{5}|BJ[489]\d{5})') & (d.date>='2017-01-01')]
    duplicate=int(d.duplicated(['date','symbol']).sum())
    if duplicate:raise ValueError(f'duplicate date/symbol {duplicate}')
    print('rows',len(d),'assets',d.symbol.nunique(),'range',d.date.min(),d.date.max(),flush=True)
    keys=['open','high','low','close','volume']
    F={}
    for k in keys:
        F[k]=d.pivot(index='date',columns='symbol',values=k).astype('float32')
    del d;gc.collect()
    tradable=(F['volume']>0)&(F['close']>0)&(F['open']>0)
    for k in F:F[k]=F[k].where(tradable)
    # Same-day return available at close, but target begins after next close.
    F['ret']=F['close']/F['close'].shift(1)-1
    F['ret']=F['ret'].where(F['ret'].abs()<.35)
    y=(F['close'].shift(-2)/F['close'].shift(-1)-1);y=y.where(y.abs()<.35)
    y5=(F['close'].shift(-6)/F['close'].shift(-1)-1);y5=y5.where(y5.abs()<1.5)
    eligible=tradable & F['close'].rolling(20,min_periods=20).count().eq(20)
    dates=F['close'].index
    # Chronological splits with six-day purge at each boundary.
    train=dates[(dates>='2018-01-01')&(dates<'2022-01-01')][:-6]
    val=dates[(dates>='2022-01-01')&(dates<'2024-01-01')][:-6]
    test=dates[dates>='2024-01-01'][:-6]
    if min(map(len,[train,val,test]))<60: raise ValueError('not enough chronological coverage')
    meta={'partitions':len(paths),'expected_partitions':args.expected,'rows':int(F['close'].notna().sum().sum()),'assets':len(F['close'].columns),'start':str(dates.min()),'end':str(dates.max()),'splits':{k:[str(v.min()),str(v.max()),len(v)] for k,v in [('train',train),('val',val),('test',test)]},'median_universe':float(eligible.sum(axis=1).median()),'target':'close[t+2]/close[t+1]-1','cost_per_unit_weight_change':.001}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    exprs={}
    for n in [1,5,10,20,60]:
        exprs[f'reversal_{n}']=f'-(close/ts_delay(close,{n})-1)'
    for n in [5,10,20,60]:
        exprs[f'low_vol_{n}']=f'-ts_std(ret,{n})'
        exprs[f'volume_shock_{n}']=f'-(volume/ts_mean(volume,{n}))'
    for n in [5,10,20]:
        exprs[f'close_position_{n}']=f'-ts_mean((2*close-high-low)/(high-low),{n})'
        exprs[f'intraday_reversal_{n}']=f'-ts_mean(close/open-1,{n})'
        exprs[f'overnight_{n}']=f'-ts_mean(open/ts_delay(close,1)-1,{n})'
        exprs[f'volume_weighted_reversal_{n}']=f'-ts_mean(ret*volume/ts_mean(volume,{n}),{n})'
        exprs[f'price_volume_corr_{n}']=f'-ts_corr(ret,volume/ts_mean(volume,{n}),{n})'
    exprs.update({'intraday_1':'-(close/open-1)','close_position_1':'-(2*close-high-low)/(high-low)','rv_combo':'rank(-(close/ts_delay(close,5)-1))+rank(-ts_std(ret,20))','volume_reversal_combo':'rank(-(close/ts_delay(close,5)-1))+rank(-(volume/ts_mean(volume,20)))','range_contraction':'-(high-low)/close'})
    if args.quick: exprs={n:exprs[n] for n in ['rv_combo','range_contraction','low_vol_20','low_vol_5','reversal_20','reversal_1','reversal_5','volume_shock_5','volume_shock_20','close_position_5','intraday_reversal_5','overnight_5','volume_weighted_reversal_5','price_volume_corr_5','volume_reversal_combo']}
    rows=[]; daily={}
    validator=LocalBacktestAdapter()
    sample={k:v.iloc[-100:,:80].astype('float64') for k,v in F.items()}
    panel=PanelDataset([str(x) for x in sample['close'].index],list(sample['close'].columns),{k:v.to_numpy(dtype='float64').tolist() for k,v in sample.items()})
    engine=LocalBacktestAdapter(panel)
    for name,expr in exprs.items():
        print('evaluating',name,flush=True)
        template=parse_fastexpr_to_ir(expr,name=name);validator.compile(template)
        direct=np.asarray(engine.evaluate_signal(template),float)
        vec=calc(template.root,sample).to_numpy()
        if not np.allclose(direct,vec,rtol=5e-4,atol=2e-6,equal_nan=True):raise ValueError(f'OSS parity failed {name}')
        s=calc(template.root,F).astype('float32'); z=evaluate(s,y,y5,eligible);del s;gc.collect()
        direction=1 if z.loc[train,'ic'].mean()>=0 else -1
        row={'name':name,'expression':expr,'sign':direction}
        for k,v in [('train',train),('val',val),('test',test)]:
            row.update({f'{k}_{a}':b for a,b in summarize(z.loc[v],direction).items()})
        rows.append(row);daily[name]=z
        pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
        print('result',name, direction,round(row['train_ic'],4),round(row['val_ic'],4),round(row['test_ic'],4),flush=True)
    res=pd.DataFrame(rows)
    # Selection uses train/validation only; test not used to set direction or rank.
    res['selection_score']=res[['train_ic','val_ic']].min(axis=1)
    res=res.sort_values('selection_score',ascending=False)
    res.to_csv(out/'results.csv',index=False)
    best=res.head(5)
    best.to_csv(out/'selected.csv',index=False)
    pd.concat({n:daily[n] for n in best.name},names=['alpha','date']).to_csv(out/'selected_daily.csv')
    print(best[['name','sign','train_ic','val_ic','test_ic','test_net_sharpe','test_turnover']].to_string(index=False),flush=True)
if __name__=='__main__':main()
