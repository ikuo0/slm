"""Render the actual reverse BoW+tad geometry, without re-training."""
import argparse
import json
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import sentencepiece as sp
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
COLORS = ['#1664ce','#008879','#b96600','#d03c54','#8241b5','#167f9e','#a44579']
INK, MUTED, LINE = '#132e49', '#536b80', '#dce5ed'
N = len(COLORS)


def geometry(ids, xy, gap):
    points = np.vstack(([0., 0.], xy[ids]))
    v = points[gap:] - points[:-gap]
    length = np.linalg.norm(v, axis=1, keepdims=True)
    unit = np.divide(v, length, out=np.zeros_like(v), where=length > 0)
    x, y = unit.T
    delta = np.column_stack((x[:-1]*x[1:] + y[:-1]*y[1:],
                             x[:-1]*y[1:] - y[:-1]*x[1:]))
    return points, unit, delta


def samples(y, offsets, xy, codec, count, gap, seed):
    rng = np.random.default_rng(seed)
    candidates = []
    for index in rng.permutation(len(offsets))[:min(len(offsets), count * 14)]:
        key = list(offsets)[index]
        a, b = offsets[key]
        best = None
        for start in rng.choice(np.arange(a,b-N), min(350,b-a-N), replace=False):
            ids = y[start:start+N][::-1]
            labels = [codec.id_to_piece(int(i)).replace('▁',' ') for i in ids]
            if len(set(ids)) != N or any('<' in t or not t.strip() or len(t)>10 for t in labels):
                continue
            points, unit, delta = geometry(ids, xy, gap)
            def separation(p):
                return np.min(np.linalg.norm(p[:,None]-p,axis=2)+np.eye(len(p))*10)
            score = min(separation(points)/np.ceil(abs(points).max()), separation(unit), separation(delta))
            score = min(score, np.min(np.linalg.norm(points[gap:]-points[:-gap],axis=1))/np.ceil(abs(points).max()))
            score = min(score, separation(unit)*0.68, separation(delta)*0.68)
            score -= 0.06*sum(any(c.isdigit() for c in t) for t in labels)
            score += 0.003*sum(len(t) for t in labels)
            if best is None or score > best[0]:
                best = score, int(start), labels
        if best is None:
            continue
        candidates.append((best[0],key,best[1],best[2]))
    candidates = list({tuple(c[3]):c for c in candidates}.values())
    if len(candidates)<count:
        raise ValueError("描画可能な文書が不足しています")
    for _,key,start,labels in sorted(candidates,reverse=True)[:count]:
        yield key,start,labels


def render(path, number, key, offset, names, coords, gap, font_path):
    scale = 2
    img = Image.new('RGB', (1800*scale,1080*scale), '#f1f5f8')
    d = ImageDraw.Draw(img)
    def pt(p):
        return tuple(round(float(x)*scale) for x in p)
    @lru_cache(None)
    def font(size):
        return ImageFont.truetype(str(font_path), size*scale)
    def text(x,y,s,size=22,color=INK,anchor='mm',bold=False):
        d.text(pt((x,y)),s,font=font(size),fill=color,anchor=anchor,
               stroke_width=int(bold),stroke_fill=color)
    def line(a,b,c=LINE,w=1):
        d.line([pt(a),pt(b)],fill=c,width=round(scale*w))
    def dot(p,r,c,outline=None):
        x,y=p
        d.ellipse([pt((x-r,y-r)),pt((x+r,y+r))],fill=c,outline=outline,width=scale*2)
    def card(x,y,w,h):
        d.rounded_rectangle([pt((x,y)),pt((x+w,y+h))],radius=16*scale,fill='white')
    def arrow(a,b,color):
        v=b-a
        u=v/np.linalg.norm(v)
        tip=b-u*17
        line(a,tip,color,3)
        perp=np.array([-u[1],u[0]])
        d.polygon([pt(tip),pt(tip-u*14+perp*6),pt(tip-u*14-perp*6)],fill=color)
    def badge(p,i,c):
        dot(p,16,c,'white')
        text(*p,str(i),17,'white',bold=True)
    def circle(cx, values, heading, sub, is_delta):
        card(cx-280,180,560,542)
        text(cx-250,220,heading,25,INK,'lm',True)
        text(cx-250,258,sub,18,MUTED,'lm')
        center=np.array([cx,484])
        for r in (81,162):
            dot(center,r,None,LINE if r==81 else '#9caec0')
        line((cx-178,484),(cx+178,484),'#adbdcc')
        line((cx,306),(cx,662),'#adbdcc')
        for dx,dy,s in [(218,0,'0°'),(0,-193,'90°'),(-222,0,'±180°'),(0,196,'−90°')]:
            text(cx+dx,484+dy,s,16,MUTED)
        for i,v in enumerate(values):
            u=v*[1,-1]
            line(center,center+162*u,COLORS[i],3)
        for i,v in enumerate(values):
            u=v*[1,-1]
            dot(center+162*u,6,COLORS[i],'white')
            badge(center+132*u,i+1,COLORS[i])
        dot(center,4,INK)
        text(cx,699,'(cos Δθ, sin Δθ)' if is_delta else '(cos θ, sin θ)',17,MUTED)
    points, unit, delta = coords
    text(44,40,f'BoW + tad    /    chABSA     ·     {number:02d}',22,'#1664ce','lm',True)
    text(1756,40,f'{key}    /    本文位置 {offset}–{offset+N-1}    /    距離 +{gap}',18,MUTED,'rm')
    text(44,99,'  '.join(names[::-1]),34,INK,'lm',True)
    text(44,147,'原文は左から右へ。計算は右端の直近トークンから過去へ進む。',20,MUTED,'lm')
    card(40,180,560,542)
    text(70,220,'01   トークンの座標と移動',25,INK,'lm',True)
    text(70,258,'原点 O から開始。矢印の色は下表と対応。',18,MUTED,'lm')
    origin=np.array([320,490])
    extent=np.ceil(abs(points).max())
    for t in np.linspace(-194,194,5):
        line((126,490+t),(514,490+t))
        line((320+t,296),(320+t,684))
    line((126,490),(514,490),'#9caec0',2)
    line((320,296),(320,684),'#9caec0',2)
    text(320,283,f'+{extent:g}',15,MUTED)
    text(320,700,f'−{extent:g}',15,MUTED)
    text(101,490,f'−{extent:g}',15,MUTED)
    text(540,490,f'+{extent:g}',15,MUTED)
    pixels=origin+points*[194,-194]/extent
    for i in range(len(unit)):
        arrow(pixels[i],pixels[i+gap],COLORS[i])
    for i,p in enumerate(pixels):
        badge(p,i or 'O',INK if i<gap else COLORS[i-gap])
    circle(900,unit,'02   方向を単位円へ','矢印の長さを 1 にそろえ、始点を重ねる。',False)
    circle(1480,delta,'03   角度差を単位円へ','番号 i は方向 i から i+1 への回転。反時計回りが正。',True)
    card(40,742,1720,294)
    text(68,779,'逆順のトークンと角度',23,INK,'lm',True)
    text(1730,779,'方向 θ は +X 軸基準    /    Δθ は −180° 〜 +180°    /    最後の方向には次の角度差なし',17,MUTED,'rm')
    for i,name in enumerate(names):
        x=66+241*i
        if i: line((x-14,812),(x-14,1010))
        text(x,832,f'{i+1}   {name}',min(22,198//(len(name)+2)),INK,'lm',True)
        text(x,872,'XY  (%+.1f, %+.1f)'%tuple(points[i+1]),16,MUTED,'lm')
        if i<len(unit):
            c=COLORS[i]
            line((x,899),(x+202,899),c,3)
            text(x,930,f'{i or "O"} → {i+gap}    θ {np.degrees(np.arctan2(*unit[i,::-1])):+.1f}°',18,c,'lm',True)
            val=f'{np.degrees(np.arctan2(*delta[i,::-1])):+.1f}°' if i<len(delta) else '—'
            text(x,978,'Δθ   '+val,24,c,'lm',True)
    text(45,1058,'頻度順の黄金角螺旋    /    7 トークンの抜粋    /    表示は L2 正規化前の角度',16,MUTED,'lm')
    img.resize((1800,1080),Image.Resampling.LANCZOS).save(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--shared',type=Path,default=ROOT/'_data/kfold/shared')
    p.add_argument('--out',type=Path,default=ROOT/'_data/visualize')
    p.add_argument('--count',type=int,default=10)
    p.add_argument('--gap',type=int,choices=range(1,6),default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--font',type=Path)
    args=p.parse_args()
    root=args.shared
    font=args.font or Path(find_spec('japanize_matplotlib').origin).parent/'fonts/ipaexg.ttf'
    xy=np.load(root/'xy.npy')
    y=np.load(root/'all/targets.npy')
    offsets=json.loads((root/'all/offsets.json').read_text())
    codec=sp.SentencePieceProcessor(model_file=str(root/'tokenizer.model'))
    if not 1<=args.count<=len(offsets):
        p.error('count は 1 以上、文書数以下です')
    args.out.mkdir(exist_ok=True,parents=True)
    records=[]
    for num,(key,start,labels) in enumerate(samples(y,offsets,xy,codec,args.count,args.gap,args.seed),1):
        ids=y[start:start+N][::-1]
        coords=geometry(ids,xy,args.gap)
        filename=f'sample_{num:02}.png'
        render(args.out/filename,num,key,start-offsets[key][0],labels,coords,args.gap,font)
        records.append(dict(file=filename,document=key,start=start,ids=ids.tolist(),
                            gap=args.gap,tokens=labels,xy=coords[0].tolist(),unit=coords[1].tolist(),
                            delta=coords[2].tolist()))
    (args.out/'samples.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
