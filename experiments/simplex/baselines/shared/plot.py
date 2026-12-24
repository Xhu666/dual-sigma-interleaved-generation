"""Render the three measured scales and in-range fits using librsvg."""
import json, math, subprocess
from pathlib import Path
from html import escape

here=Path(__file__).resolve().parents[2] / 'work' / 'baselines' / 'shared'
data=json.loads((here/'scaling.json').read_text())
x=data['log10_params_in_millions']
ink='#142E42'
grey='#536777'
grid='#DCE5EA'
W,H=1560,680
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
     '<rect width="100%" height="100%" fill="white"/>']
def label(x,y,s,sz=20,c=ink,anchor="start",weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" text-anchor="{anchor}" font-weight="{weight}" font-family="Arial, PingFang SC, Hiragino Sans GB, sans-serif">{escape(s)}</text>')
def line(a,b,c,d,col=grid,w=1.3,dash=''):
    svg.append(f'<path d="M {a} {b} L {c} {d}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
def dot(cx,cy,color):
    svg.append(f'<circle cx="{cx}" cy="{cy}" r="8" fill="{color}" stroke="white" stroke-width="2.5"/>')

label(52,61,'单纯形任务的模型规模与生成表现',37,weight=700)
label(53,105,'Nelder–Mead    /    迭代预算 1–3 次    /    10 万道训练题    /    3 个 epoch    /    5,000 道验证题',21,grey)
dot(1130,65,ink)
label(1150,72,'实测值',20)
line(1265,65,1332,65,ink,3,'9 6')
label(1348,72,'区间内拟合',20)
line(52,138,1508,138)
def ticks(minimum,maximum,rate):
    span=max(maximum-minimum,1e-6)
    approx=span/4
    power=10**math.floor(math.log10(approx))
    spacing=min([1,1.5,2,2.5,3,4,5,6,8,10],key=lambda n:abs(n*power-approx))*power
    low=0 if rate else math.floor((minimum-span*.03)/spacing)
    high=math.ceil((maximum+span*.12)/spacing)
    return [i*spacing for i in range(low,high+1)]

def panel(j,key,title,note,color):
    f=data['fits'][key]
    rate=key!='nll'
    def pred(z):
        v=f['intercept']+f['slope']*z
        return 100/(1+math.exp(-v)) if rate else v
    values=[v*(100 if rate else 1) for v in f['observed']]
    ys=ticks(0 if rate else min(*values,pred(x[0]),pred(x[-1])),max(*values,pred(x[0]),pred(x[-1])),rate)
    left=119+j*494
    right=left+388
    y0=512
    y1=252
    X=lambda v:left+39+(v-x[0])/(x[-1]-x[0])*(right-left-81)
    Y=lambda v:y0-(v-ys[0])/(ys[-1]-ys[0])*(y0-y1)
    label(left-65,185,title,27,color,weight=700)
    label(left-65,219,note,19,grey)
    for v in ys:
        line(left,Y(v),right,Y(v))
        text=f'{v:g}%' if rate else f'{v:.2f}'.replace('-','−')
        label(left-13,Y(v)+6,text,18,grey,'end')
    line(left,y0,right,y0,'#93A6B1',1.6)
    zs=[x[0]+(x[-1]-x[0])*i/120 for i in range(121)]
    pts=' '.join(f'{X(z):.2f},{Y(pred(z)):.2f}' for z in zs)
    svg.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="3.4" stroke-dasharray="9 6" fill="none"/>')
    for z,y,t in zip(x,values,['0.334M','1M','10.03M']):
        cx,cy=X(z),Y(y)
        line(cx,y0,cx,y0+6,'#93A6B1')
        label(cx,y0+34,t,19,grey,'middle')
        dot(cx,cy,color)
        text=f'{y:.2f}%' if rate else f'{y:.3f}'.replace('-','−')
        offset=33 if cy+30<y0 and Y(pred(z))<cy-4 else -17
        if key=='joint' and z==x[-1]: offset=-19
        if key=='joint' and z==x[0]: offset=-34
        label(cx,cy+offset,text,21,color,'middle',700)

panel(0,'nll','验证集联合负对数似然 ↓','给定真实历史，每个目标对象的均值','#235CAB')
panel(1,'answer','答案正确率 ↑','自由生成，终点和函数值误差均小于 0.1','#087869')
panel(2,'joint','联合成功率 ↑','自由生成，答案正确且整条轨迹合法','#B44924')
label(780,594,'模型参数量（对数刻度）',20,ink,'middle',500)
line(52,617,1508,617)
label(53,654,'横轴取 log₁₀ 参数量。损失采用线性拟合，成功率采用逻辑回归。每个规模仅训练一次，虚线仅描述三个实测规模内的趋势。',19,grey)
svg.append('</svg>')
file=here/'scaling.svg'
file.write_text('\n'.join(svg))
for ext in ('png','pdf'):
    opts=['--width','2496'] if ext=='png' else []
    subprocess.run(['rsvg-convert','-f',ext,*opts,'-o',str(file.with_suffix('.'+ext)),str(file)],check=True)
