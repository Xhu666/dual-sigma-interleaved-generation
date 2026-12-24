"""One chart per validation metric, with two explicit extrapolations to 10M."""
import csv
import math
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape

here = Path(__file__).resolve().parent

def rows(name):
    with (here/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

data = rows("measured.csv")
curves = {r["metric"]: r for r in rows("scenarios.csv")}
navy, grey, rule = "#142F42", "#4B6575", "#D9E4E9"
teal, violet, orange = "#006F68", "#5452AE", "#B44A1D"

def chart(key, title, description, ticks):
    c = {k:float(v) for k,v in curves[key].items() if k!="metric"}
    n = [float(r["parameters"]) for r in data]+[c["ten_m_params"]]
    y = [float(r[key]) for r in data]
    left, right, top, bottom = 139, 1175, 196, 651
    X = lambda z: left+(right-left)*math.log(z/n[0])/math.log(n[3]/n[0])
    Y = lambda v: bottom-(bottom-top)*(v-ticks[0])/(ticks[-1]-ticks[0])
    def fmt(v, tick=False):
        if key=="nll":
            return (f"{v:.1f}" if tick else f"{v:.3f}").replace("-", "−")
        return f"{v:.0%}" if tick else f"{v:.2%}"
    def power(z):
        return c["limit"]-c["A"]*(z/n[1])**(-c["alpha"])
    def samples(a,b):
        return [(X(z),Y(power(z))) for z in (a*(b/a)**(j/100) for j in range(101))]

    svg=['<svg width="1460" height="824" viewBox="0 0 1460 824" xmlns="http://www.w3.org/2000/svg">',
         '<rect width="100%" height="100%" fill="white"/>']
    def text(x,y,s,size=21,color=navy,anchor="start",weight=400):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{color}" '
                   f'font-family="Arial, PingFang SC, sans-serif" font-size="{size}" '
                   f'font-weight="{weight}">{escape(str(s))}</text>')
    def line(coords,color=rule,width=1.3,dash=""):
        pts=" ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
        attr=f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" '
                   f'stroke-linejoin="round" stroke-linecap="round"{attr}/>')
    def marker(x,y,color,solid=True,r=8):
        fill,stroke=(color,"white") if solid else ("white",color)
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="3.5"/>')

    text(52,64,title,39,navy,weight=700)
    text(53,104,description,21,grey)
    text(1406,61,"双 σ   /   Nelder–Mead",23,teal,"end",600)
    text(1406,103,"迭代预算 1–3 轮",20,grey,"end")
    for x,label,col,dash in [(56,"实测点及饱和幂律拟合",teal,""),(485,"按幂律外推",orange,"10 8"),
                             (833,"延续 1M 到 3.16M 的对数斜率",violet,"3 8")]:
        line([(x,149),(x+57,149)],col,3.5,dash)
        marker(x+28,149,col,not dash,6.5)
        text(x+74,156,label,20,col,weight=600)

    svg.append(f'<rect x="{X(n[2])}" y="{top}" width="{1410-X(n[2])}" height="{bottom-top}" fill="#F4F6FA"/>')
    for v in ticks:
        line([(left,Y(v)),(right,Y(v))])
        text(left-26,Y(v)+7,fmt(v,True),20,grey,"end")
    for i,z in enumerate(n):
        line([(X(z),top),(X(z),bottom)],"#C8D6E1" if i==2 else rule,1.5,"4 6")
        text(X(z),694,["333K","1M","3.16M","10M（外推）"][i],24,navy if i<3 else grey,"middle",600)
    text(1408,694,"参数量",19,grey,"end")
    line(samples(n[0],n[2]),teal,4.3)
    line(samples(n[2],n[3]),orange,3.8,"10 8")
    line([(X(n[2]),Y(y[2])),(right,Y(c["recent_slope"]))],violet,3.8,"3 8")
    for i,v in enumerate(y):
        marker(X(n[i]),Y(v),teal,True,9.5)
        if i==0:
            text(X(n[i])+17,Y(v)+(-16 if key=="nll" else 36),fmt(v),26,teal,"start",700)
        else:
            text(X(n[i]),Y(v)-22,fmt(v),26,teal,"middle",700)
    results=sorted([(Y(c["diminishing"]),c["diminishing"],orange),
                    (Y(c["recent_slope"]),c["recent_slope"],violet)])
    mid=(results[0][0]+results[1][0])/2
    for i,(cy,v,col) in enumerate(results):
        pos=min(cy,mid-26) if i==0 else max(cy,mid+26)
        line([(right+10,cy),(right+33,pos),(right+49,pos)],col,1.7)
        marker(right,cy,col,False,8)
        text(right+61,pos+8,fmt(v),26,col,weight=700)
    line([(51,723),(1409,723)])
    text(53,761,"参数量采用对数刻度。333K、1M 取原训练第 29、41 轮，3.16M 取重置 AdamW 动量后续训的第 38 轮。",20,grey)
    text(53,796,"三点恰好确定三个拟合参数。虚线给出两种假设下的推算，10M 尚无同条件实测结果。",20,grey)
    source=here/f"{key}.svg"
    source.write_text("\n".join(svg+["</svg>"]),encoding="utf-8")
    for ext,args in [("png",["-w","2190"]),("pdf",[])]:
        subprocess.run(["rsvg-convert","-f",ext,*args,"-o",str(source.with_suffix("."+ext)),str(source)],check=True)

chart("joint","整链成功率随模型规模的变化","原验证集 5,000 题   ·   指令与槽位匹配，过程回放通过，最终答案误差小于 0.1",
      [v/100 for v in range(35,76,5)])
chart("answer","最终答案正确率随模型规模的变化","原验证集 5,000 题   ·   返回点的欧氏距离和目标值的绝对误差均小于 0.1",
      [v/100 for v in range(68,89,4)])
chart("three","实际迭代三轮的题目，整链成功率如何变化","原验证集中参考解实际执行三轮的 1,521 道题   ·   整链判定容差为 0.1",
      [v/100 for v in range(10,51,5)])
chart("nll","验证损失随模型规模的变化","原验证集 5,000 题   ·   给定真实前缀，按 97,273 个目标对象计算平均联合 NLL，越低越好",
      [v/10 for v in range(-51,-38,2)])
