"""Measured validation results and in-range log-parameter fits."""
import json
import math
from pathlib import Path
import subprocess
from html import escape

here=Path(__file__).resolve().parents[2] / 'work' / 'baselines' / 'sigma'
fits=json.loads((here/'scaling.json').read_text())['fits']
families=('shared','split')
names={'shared':'单 σ','split':'双 σ'}
colors={'shared':'#965533','split':'#006D82'}
ink,muted,rule='#162E42','#4E6576','#D8E3E9'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1680" height="900" viewBox="0 0 1680 900">',
     '<rect width="100%" height="100%" fill="white"/>']

def text(x,y,s,sz=22,color=ink,align='start',weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-family="Arial, PingFang SC, Hiragino Sans GB, sans-serif" font-size="{sz}" fill="{color}" text-anchor="{align}" font-weight="{weight}">{escape(s)}</text>')

def line(x,y,x2,y2,col=rule,w=1.4,dash="none"):
    svg.append(f'<path d="M{x},{y} L{x2},{y2}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash}"/>')

def mark(f,x,y):
    if f=='shared':
        svg.append(f'<path d="M{x},{y-12} l12,12 -12,12 -12,-12 Z" fill="white" stroke="{colors[f]}" stroke-width="3.2"/>')
    else:
        svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{colors[f]}" stroke="white" stroke-width="1.4"/>')

def trend(f,x):
    value=f['intercept']+f['slope']*x
    return value if f['link']=='identity' else 100/(1+math.exp(-value))

def axis(key,extent):
    lo,hi=(min(extent),max(extent)) if key=='nll' else (0,max(extent))
    span=hi-lo
    scale=10**math.floor(math.log10(span/4))
    step=min([1,1.5,2,2.5,3,4,5,6,8,10],key=lambda i:abs(i*scale-span/4))*scale
    floor=math.floor((lo-.05*span)/step) if key=='nll' else 0
    ceiling=math.ceil((hi+.055*span)/step)
    return [k*step for k in range(floor,ceiling+1)]

text(54,66,'单纯形求解  /  单 σ 与双 σ 的规模对照',39,weight=700)
text(56,112,'训练 10 万题，3 轮  ·  迭代预算 1–3 步  ·  同一批 5,000 道验证题',23,muted)
for i,k in enumerate(families):
    x=1110+i*150
    mark(k,x,73)
    text(x+24,81,names[k],24,colors[k],weight=600)
line(1396,73,1460,73,muted,3.4,"9 6")
text(1476,81,'区间内拟合',22,muted)
line(54,148,1626,148)
for index,(key,title,subtitle) in enumerate((
    ('nll','真实前缀下的验证损失 ↓','每个目标对象的平均负对数似然'),
    ('answer','答案正确率 ↑','返回点距离、函数值误差均小于 0.1'),
    ('joint','联合成功率 ↑','答案正确，指令匹配且整链回放通过'))):
    models={f:fits[f][key] for f in families}
    left=54+index*539
    text(left,207,title,28,weight=700)
    text(left,247,subtitle,20,muted)
    extent=[]
    for m in models.values():
        extent.extend([trend(m,x) for x in m['x']])
        extent.extend(v*(1 if key=='nll' else 100) for v in m['observed'])
    ticks=axis(key,extent)
    x0=left+78
    x1=left+475
    low=min(m['x'][0] for m in models.values())
    high=max(m['x'][-1] for m in models.values())
    X=lambda z:x0+37+(z-low)/(high-low)*(x1-x0-74)
    Y=lambda v:583-(v-ticks[0])/(ticks[-1]-ticks[0])*292
    for tick in ticks:
        label=f'{tick:.2f}'.replace('-','−') if key=='nll' else f'{tick:g}%'
        line(x0,Y(tick),x1,Y(tick))
        text(x0-12,Y(tick)+7,label,19,muted,'end')
    line(x0,583,x1,583,'#93A9B5')
    for z,label in zip(models['split']['x'],('333K','1M','10M')):
        line(X(z),583,X(z),591,'#93A9B5')
        text(X(z),621,label,21,muted,'middle')
    for family,m in models.items():
        xs=[m['x'][0]+i*(m['x'][-1]-m['x'][0])/120 for i in range(121)]
        points=' '.join(f'{X(z):.2f},{Y(trend(m,z)):.2f}' for z in xs)
        svg.append(f'<polyline points="{points}" stroke="{colors[family]}" stroke-dasharray="9 6" stroke-width="3.2" fill="none"/>')
    for i,(family,m) in enumerate(models.items()):
        yrow=682+49*i
        text(left,yrow,names[family],21,colors[family],weight=600)
        for z,obs in zip(m['x'],m['observed']):
            label=f'{obs:.3f}'.replace('-','−') if key=='nll' else f'{obs*100:.2f}%'
            text(X(z),yrow,label,22,colors[family],'middle',600)
            mark(family,X(z),Y(obs if key=='nll' else obs*100))
    line(left,646,left+484,646)
line(54,773,1626,773)
text(54,820,'横轴为参数量的对数。标记和表中数字为实测值，虚线为三点拟合。10M 从 3 层加深到 6 层，注意力头数从 4 增至 8。',21,muted)
text(54,859,'两项成功率均使用自由生成结果，解析失败计入分母。每种配置训练一次，曲线只描述本次实验范围。',21,muted)
svg.append('</svg>')
file=here/'scaling.svg'
file.write_text('\n'.join(svg))
for fmt in ('png','pdf'):
    opt=['-w','2520'] if fmt=='png' else []
    subprocess.run(['rsvg-convert','-f',fmt,*opt,'-o',str(file.with_suffix('.'+fmt)),str(file)],check=True)
