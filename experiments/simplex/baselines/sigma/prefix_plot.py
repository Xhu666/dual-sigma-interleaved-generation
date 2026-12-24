"""Compare the integer length of the uninterrupted correct prefix and position-wise pass rates."""
import json
import subprocess
from html import escape
from pathlib import Path

base=Path(__file__).resolve().parents[2] / 'work' / 'baselines' / 'sigma'
data=json.loads((base/'prefix.json').read_text())['models']
ink,muted,grid='#132F42','#4B6272','#D9E4EB'
series=(('shared','单 σ','#A45930'),('split','双 σ','#006F83'))
sizes=('333k','1m','10m')
svg=[]


def begin(width,height):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
    svg.append('<rect width="100%" height="100%" fill="white"/>')
    svg.append('<defs><pattern id="end" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-1,1 L1,-1 M0,7 L7,0 M6,8 L8,6" stroke="white" stroke-width="2.8"/></pattern></defs>')


def text(x,y,msg,size=20,c=ink,a='start',w=400):
    svg.append(f'<text x="{x}" y="{y}" font-family="Arial, PingFang SC, Hiragino Sans GB, sans-serif" font-size="{size}" fill="{c}" text-anchor="{a}" font-weight="{w}">{escape(str(msg))}</text>')


def rect(x,y,w,h,c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')


def line(x,y,x2,y2,c=grid,width=1):
    svg.append(f'<path d="M{x},{y} L{x2},{y2}" stroke="{c}" stroke-width="{width}"/>')


def save(stem):
    svg.append('</svg>')
    source=base/(stem+'.svg')
    source.write_text('\n'.join(svg))
    for fmt in ('png','pdf'):
        args=['-w','2520'] if fmt=='png' else []
        subprocess.run(['rsvg-convert','-f',fmt,*args,'-o',str(source.with_suffix('.'+fmt)),str(source)],check=True)


def distribution():
    begin(1680,1130)
    text(48,57,'单纯形求解  /  从第一个输出起，能连续答对多少个对象？',36,w=700)
    text(50,101,'每组 5,000 题。横轴为首次出错前连续正确的对象数，纵轴为题数。每行的纵轴刻度不同。',22,muted)
    for i,(_,name,c) in enumerate(series):
        x=1105+i*145
        rect(x,46,29,23,c)
        text(x+41,66,name,23,c,w=600)
    rect(1400,46,29,23,muted)
    rect(1400,46,29,23,'url(#end)')
    text(1440,66,'其中整链成功',22,muted)
    line(48,132,1632,132)
    left,right=310,1634
    step=(right-left)/17
    for row,(size,cap) in enumerate(zip(sizes,[2500,1600,1000])):
        bottom=375+row*295
        y=lambda count:bottom-count*193/cap
        text(50,bottom-149,size.upper(),32,w=700)
        text(50,bottom-107,'平均连续正确数',19,muted)
        for i,(key,name,c) in enumerate(series):
            g=data[key+'_'+size]['joint']
            text(50,bottom-66+41*i,name,22,c,w=600)
            text(208,bottom-66+41*i,format(g['mean'],'.2f'),25,c,'end',700)
        for v in [0,cap//2,cap]:
            line(left,y(v),right,y(v),grid if v else '#879BA9',1.4)
            text(left-14,y(v)+6,format(v,','),18,muted,'end')
        for j in range(17):
            mid=left+step*(j+.5)
            text(mid,bottom+31,j if j<16 else '≥16',19,ink,'middle',600 if j in (4,5,11) else 400)
            for i,(key,name,c) in enumerate(series):
                hist=data[key+'_'+size]['joint']['histogram']
                bins=hist[j:j+1] if j<16 else hist[16:]
                count=sum(b['total'] for b in bins)
                success=sum(b['completed'] for b in bins)
                x=mid-26+28*i
                if count:
                    svg.append(f'<g><title>{name}，连续正确 {j if j<16 else "≥16"} 个，共 {count} 题，其中整链成功 {success} 题。</title>')
                    rect(x,y(count),24,bottom-y(count),c)
                    if success:
                        rect(x,y(count),24,y(count-success)-y(count),'url(#end)')
                    if count>=cap*.50:
                        text(x+(6 if i==0 else 18),y(count)-10,str(count),17,c,'middle',600)
                    svg.append('</g>')
        line(48,bottom+57,1632,bottom+57)
    text(49,1067,'输入的 8 个对象不计。每个操作、标量、二维点和结束符各算 1 个对象。长度 0 表示首个对象就错了。',21,muted)
    g=data['split_10m']['joint']['histogram'][11]
    text(49,1104,f"以 10M 双 σ 为例，连续正确 11 个对象的 {g['total']} 题中，{g['failed_next']} 题在第 12 个对象首次出错，{g['completed']} 题正确结束。",21,ink,w=600)
    save('prefix-distribution')


def through():
    begin(1680,870)
    text(50,58,'单纯形求解  /  到第几个对象仍保持全对？',36,w=700)
    text(50,104,'第 j 项的比例为从第 1 项到第 j 项全部正确的题数，除以参考链至少有 j 项的题数。已结束的短链移出分母。',21,muted)
    for i,(_,name,c) in enumerate(series):
        x=1325+i*165
        line(x,48,x+46,48,c,4)
        text(x+58,55,name,23,c,w=600)
    line(50,137,1630,137)
    selected=(5,6,11,12)
    for i,size in enumerate(sizes):
        left=48+i*540
        text(left,192,size.upper(),30,w=700)
        X=lambda j:left+70+(j-1)*27.4
        Y=lambda v:524-287*v
        for j in selected:
            rect(X(j)-12,237,24,287,'#EFF4F6')
        for v in [0,.25,.50,.75,1]:
            line(X(1)-10,Y(v),X(16)+10,Y(v),grid if v else '#95A8B4',1.3)
            text(X(1)-19,Y(v)+6,f'{v:.0%}',17,muted,'end')
        for j in range(1,17):
            text(X(j),554,j,17,ink if j in selected else muted,'middle',700 if j in selected else 400)
        for name,label,c in series:
            rows=data[name+'_'+size]['joint']['positions']
            coords=[(X(r['position']),Y(r['among_eligible'])) for r in rows[:16]]
            pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in coords)
            svg.append(f'<polyline fill="none" stroke="{c}" stroke-width="3.6" stroke-linejoin="round" points="{pts}"/>')
            for x,y in coords:
                if name=='shared':
                    rect(x-5,y-5,10,10,c)
                else:
                    svg.append(f'<circle cx="{x}" cy="{y}" r="4.9" stroke="white" stroke-width="1.2" fill="{c}"/>')
        text(left,608,'位置',19,muted)
        for j,k in enumerate(selected):
            text(left+129+j*102,608,f'第 {k} 项',19,muted,'middle')
        line(left,623,left+493,623)
        for a,(name,label,c) in enumerate(series):
            text(left,661+42*a,label,22,c,w=600)
            for j,k in enumerate(selected):
                row=data[name+'_'+size]['joint']['positions'][k-1]
                text(left+129+j*102,661+42*a,f"{row['among_eligible']:.2%}",21,c,'middle',600)
    line(50,741,1630,741)
    text(50,787,'横轴按生成顺序编号，图中显示前 16 个对象。第 5、6 项通常是反射点和它的函数值。第 12 项取决于前面的操作。',21,muted)
    at11,at12=(f"{r['correct_through']:,} / {r['eligible']:,}" for r in data['split_10m']['joint']['positions'][10:12])
    text(50,827,f'10M 双 σ 在第 11 项仍有 {at11} 题全对，到第 12 项剩 {at12} 题。分母随参考链长度变化。',21,ink,w=600)
    save('prefix-through')


if __name__=='__main__':
    distribution()
    through()
