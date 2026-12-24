"""Matched-size validation and wall-clock figures for the simplex comparison."""
from html import escape
import json
from pathlib import Path
import subprocess

out = Path(__file__).resolve().parents[1] / 'work' / 'baselines'
data = json.loads((out/'comparison.json').read_text())
runs = {(r['size'],r['model']):r for r in data['runs']}
sizes = ('333k','1m')
models = {'discrete':('纯离散','#705097'), 'shared':('单 σ','#A45630'), 'split':('双 σ','#006C80')}
ink, muted, rule = '#132F42', '#4B6272', '#D9E4EB'
svg = []


def text(x,y,s,sz=22,c=ink,anchor='start',weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-family="Arial, PingFang SC, Hiragino Sans GB, sans-serif" font-size="{sz}" fill="{c}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')


def line(x,y,x2,y2,c=rule,w=1.4):
    svg.append(f'<path d="M{x},{y} L{x2},{y2}" stroke="{c}" stroke-width="{w}"/>')


def mark(key,x,y):
    c = models[key][1]
    if key == 'discrete':
        svg.append(f'<rect x="{x-8}" y="{y-8}" width="16" height="16" fill="{c}"/>')
    elif key == 'shared':
        svg.append(f'<path d="M{x},{y-12}l12,12 -12,12 -12,-12Z" fill="white" stroke="{c}" stroke-width="3"/>')
    else:
        svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{c}" stroke="white" stroke-width="1.5"/>')


def begin(height,title,subtitle):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="1680" height="{height}" viewBox="0 0 1680 {height}"><rect width="100%" height="100%" fill="white"/>')
    text(52,63,title,39,weight=700)
    text(54,108,subtitle,23,muted)
    for i,(key,(name,c)) in enumerate(models.items()):
        x = 1185+i*163
        mark(key,x,59)
        text(x+22,67,name,24,c,weight=600)
    line(52,140,1628,140)


def save(stem):
    source = out/(stem+'.svg')
    source.write_text('\n'.join(svg+['</svg>']))
    for fmt,opts in [('pdf',[]),('png',['-w','2520'])]:
        subprocess.run(['rsvg-convert','-f',fmt,*opts,'-o',str(source.with_suffix('.'+fmt)),str(source)],check=True)


def scaling():
    begin(913,'单纯形求解  /  从 333K 扩到 1M 后的表现',
          '五位小数逐字符基线与两种混合模型  ·  训练 10 万题，3 轮  ·  同一批 5,000 道验证题，迭代预算 1–3 步')
    panels = [('answer','答案正确率','返回点距离和函数值误差均小于 0.1',35,5),
              ('joint','联合成功率','答案正确，且指令、类型和回放均通过',5,1),
              ('mean_prefix','平均连续正确长度','首次出错前连续正确的输出对象数',6,1)]
    for col,(metric,title,description,top,step) in enumerate(panels):
        left = 52+col*540
        text(left,199,title,29,weight=700)
        text(left,238,description,20,muted)
        percent = metric != 'mean_prefix'
        unit = '%' if percent else ''
        y = lambda v: 555-275*v/top
        for tick in range(0,top+1,step):
            line(left+63,y(tick),left+484,y(tick),rule if tick else '#95A8B4')
            text(left+50,y(tick)+6,f'{tick}{unit}',19,muted,'end')
        a,b = left+102,left+446
        text(a,599,'333K',21,muted,'middle')
        text(b,599,'1M',21,muted,'middle')
        line(left,624,left+490,624)
        for j,(label,x) in enumerate(zip(('模型','333K','1M','增量（百分点）' if percent else '增量（个）'),(0,146,270,411))):
            text(left+x,660,label,19,muted,'middle' if j else 'start')
        for j,(key,(name,c)) in enumerate(models.items()):
            pair = [runs[s,key] for s in sizes]
            v,w = [r[metric]*100/r['n'] if percent else r[metric] for r in pair]
            line(a,y(v),b,y(w),c,4)
            mark(key,a,y(v))
            mark(key,b,y(w))
            baseline = 705+45*j
            text(left,baseline,name,22,c,weight=600)
            change = f'{w-v:+.2f}'.replace('-','−') if v!=w else '0.00'
            for offset,label in zip((146,270,411),(f'{v:.2f}{unit}',f'{w:.2f}{unit}',change)):
                text(left+offset,baseline,label,22,c,'middle',600)
    line(52,831,1628,831)
    text(53,877,'标记为两次规模实验的实测值，连线仅表示变化方向。每组训练一次。连续正确长度按对象计数，二维点占一项，输入不计入。',21,muted)
    save('scaling')


def timing():
    begin(706,'单纯形求解  /  训练与推理用时',
          '五位小数逐字符基线与两种混合模型  ·  Apple M5，MPS  ·  批量 64  ·  单位为秒，越短越快')
    for col,(metric,title,limit,ticks) in enumerate((
            ('train_s','训练 10 万题，3 轮',1200,[0,300,600,900,1200]),
            ('free_s','自由生成、回放和写盘，5,000 题',70,[0,20,40,60]))):
        left = 52+col*818
        text(left,196,title,28,weight=700)
        start = left+113
        x = lambda t:start+534*t/limit
        for tick in ticks:
            text(x(tick),246,f'{tick:,}',19,muted,'middle')
            line(x(tick),261,x(tick),582,rule if tick else '#9AAEBB')
        for i,size in enumerate(sizes):
            mid = 330+177*i
            text(left,mid+8,size.upper(),24,weight=700)
            for j,(key,(name,c)) in enumerate(models.items()):
                cy = mid+44*(j-1)
                value = runs[size,key][metric]
                svg.append(f'<rect x="{start}" y="{cy-13}" width="{x(value)-start}" height="26" fill="{c}"><title>{size.upper()} {name} {value:.2f} 秒</title></rect>')
                text(x(value)+13,cy+8,f'{value:,.2f}',22,c,weight=600)
        line(left,418,left+743,418)
    line(52,605,1628,605)
    for i,key in enumerate(('train_s','free_s')):
        small,large = [data['discrete_time_over_model_time'][s]['split'][key] for s in sizes]
        text(53+i*818,659,f'纯离散耗时为双 σ 的 {small:.2f} 倍（333K）和 {large:.2f} 倍（1M）。',22,ink,weight=600)
    save('timing')


if __name__ == '__main__':
    scaling()
    timing()
