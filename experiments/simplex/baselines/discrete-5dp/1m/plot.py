"""Two observed scales per model family. Lines are not fitted extrapolations."""
import json
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parents[3] / 'work' / 'baselines' / 'discrete-5dp' / '1m'
stats = json.loads((here/'scaling.json').read_text())
ink, grey, grid = '#172F42','#4A6172','#D9E2E8'
colors = {'mixed':'#08766D', 'discrete':'#AB4A21'}
pic = ['<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="660" viewBox="0 0 1420 660">',
       '<rect width="1420" height="660" fill="white"/>']
def text(x,y,s,sz=20,c=ink,align='start',weight=400):
    pic.append(f'<text x="{x}" y="{y}" font-size="{sz}" text-anchor="{align}" fill="{c}" font-weight="{weight}" font-family="Arial, PingFang SC, Hiragino Sans GB, sans-serif">{s}</text>')
def line(x,y,u,v,c=grid,w=1.3):
    pic.append(f'<path d="M{x},{y} L{u},{v}" stroke="{c}" stroke-width="{w}"/>')
def point(x,y,f):
    if f=='mixed':
        pic.append(f'<circle cx="{x}" cy="{y}" r="8.5" fill="{colors[f]}" stroke="white" stroke-width="2"/>')
    else:
        pic.append(f'<rect x="{x-8}" y="{y-8}" width="16" height="16" fill="{colors[f]}" stroke="white" stroke-width="2"/>')

text(48,58,'单纯形任务中模型规模对生成结果的影响',35,weight=700)
text(49,101,'迭代预算 1–3 次    /    训练 10 万题，3 个 epoch    /    验证 5,000 题',21,grey)
for xc,f,t in [(1040,'mixed','联合仿射'),(1210,'discrete','纯离散')]:
    line(xc-20,65,xc+20,65,colors[f],4)
    point(xc,65,f)
    text(xc+32,73,t,22,colors[f],weight=600)
line(48,133,1372,133)
for j,(key,title,sub,step) in enumerate([('answer','答案正确率','终点距离和返回函数值误差均小于 0.1',5),
                                         ('joint','联合成功率','答案正确，且整条轨迹通过独立回放与指令检查',.5)]):
    info=stats[key]
    rates={k:v*100/info['n'] for k,v in info['counts'].items()}
    x0=53+j*694
    text(x0,180,title,26,weight=700)
    text(x0,215,sub,19,grey)
    while max(rates.values())>6*step: step*=2
    def ypos(value): return 523-258*value/(step*6)
    for k in range(7):
        y=ypos(k*step)
        if k or min(rates.values())>0:
            line(x0+79,y,x0+610,y,grid if k else grey)
        text(x0+66,y+6,f'{k*step:g}%',17,grey,'end')
    xs=[x0+171,x0+503]
    for x,s in zip(xs,['333K','1M']):
        text(x,566,s,21,ink,'middle',600)
    for f,c in colors.items():
        vs=[rates[f+'_'+s] for s in ['333k','1m']]
        ys=list(map(ypos,vs))
        line(xs[0],ys[0],xs[1],ys[1],c,4)
        for i,(x,y,v) in enumerate(zip(xs,ys,vs)):
            point(x,y,f)
            text(x+(-16 if not i else 16),y+6,f'{v:.2f}%',20,c,'end' if not i else 'start',700)
line(48,593,1372,593)
text(49,633,'两组使用相同题目和训练步数。纯离散模型逐位生成五位小数。连线仅连接实测值，每种设置一个训练种子。',19,grey)
pic.append('</svg>')
svg=here/'paired-scaling.svg'
svg.write_text('\n'.join(pic))
for ext in ['png','pdf']:
    flags=['-w','2272'] if ext=='png' else []
    subprocess.run(['rsvg-convert','-f',ext,*flags,'-o',str(svg.with_suffix('.'+ext)),str(svg)],check=True)
