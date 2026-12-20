"""Re-express the original joint-success fit on log-log axes."""
import csv
import math
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent

def rows(name):
    with (here / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

measured = rows("measured.csv")
fit = next(r for r in rows("scenarios.csv") if r["metric"] == "joint")
ceiling, alpha = float(fit["limit"]), float(fit["alpha"])
ns = [int(r["parameters"]) for r in measured] + [int(fit["ten_m_params"])]
rates = [float(r["joint"]) for r in measured] + [float(fit["diminishing"])]
gaps = [100*(ceiling-rate) for rate in rates]
for n,gap in zip(ns,gaps):
    assert math.isclose(gap,100*float(fit["A"])*(n/ns[1])**(-alpha))

ink, teal, grey, orange = "#142F42","#006F68","#4B6575","#B44A1D"
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="748">',
       '<rect width="100%" height="100%" fill="white"/>']
def text(x,y,s,size=21,color=ink,anchor="start",weight=400):
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
               f'font-family="Arial, PingFang SC, sans-serif" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')
def line(x,y,u,v,c="#D9E4E9",w=1.4,dash="none"):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')

X=lambda n: 139+1056*math.log(n/ns[0])/math.log(ns[-1]/ns[0])
Y=lambda g: 182+90*math.log2(32/g)
text(48,60,"整链成功率离拟合上限还有多远？",36,ink,weight=700)
text(50,103,f"原验证集 5,000 题   ·   双对数坐标   ·   纵轴为拟合上限 {ceiling:.2%} 减去整链成功率",22,grey)
text(1308,59,f"斜率 −{alpha:.3f}",25,teal,"end",700)
text(49,159,"差距（百分点）",20,grey)
text(1308,159,"虚线表示 10M 外推",20,orange,"end")
for g in (32,16,8,4,2):
    line(139,Y(g),1195,Y(g))
    text(113,Y(g)+7,str(g),21,grey,"end")
for i,n in enumerate(ns):
    line(X(n),182,X(n),542,"#CCDCE5",1.4,"5 6")
    text(X(n),584,["333K","1M","3.16M","10M"][i],23,grey if i==3 else ink,"middle",600)
text(1312,584,"参数量",19,grey,"end")
line(X(ns[0]),Y(gaps[0]),X(ns[2]),Y(gaps[2]),teal,4.5)
line(X(ns[2]),Y(gaps[2]),X(ns[3]),Y(gaps[3]),orange,4,"10 8")
for i,(n,gap) in enumerate(zip(ns,gaps)):
    x,y=X(n),Y(gap)
    fill,stroke=(teal,"white") if i<3 else ("white",orange)
    svg.append(f'<circle cx="{x}" cy="{y}" r="10" fill="{fill}" stroke="{stroke}" stroke-width="4"/>')
    text(x+24,y-12,f"{gap:.2f}",26,teal if i<3 else orange,"start",700)
line(50,620,1310,620)
text(50,662,"这三个规模中，参数量每增至约 3 倍，整链成功率与拟合上限的差距就缩小约一半。",22,ink,weight=600)
text(50,707,"上限、系数和指数由同三个观测点拟合得到。三点共线不能独立验证幂律，也不能证明模型的性能上限。",20,grey)
src=here/"joint-loglog.svg"
src.write_text("\n".join(svg+["</svg>"]),encoding="utf-8")
for ext,opts in [("png",["-w","2040"]),("pdf",[])]:
    subprocess.run(["rsvg-convert","-f",ext,*opts,"-o",str(src.with_suffix("."+ext)),str(src)],check=True)
