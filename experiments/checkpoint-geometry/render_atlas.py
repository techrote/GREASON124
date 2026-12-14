#!/usr/bin/env python3
"""Generate a common-scale attention displacement atlas from weight receipts."""
import argparse,json
from pathlib import Path

def color(v):
    palette=[(14,26,46),(35,72,114),(55,129,156),(107,184,153),(244,213,115)]
    f=min(max(v/.22,0),1)*4
    i=min(int(f),3); t=f-i
    return "#"+"".join(f"{round(a*(1-t)+b*t):02x}" for a,b in zip(palette[i],palette[i+1]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--directory",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    b=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 865 640" role="img" aria-labelledby="title desc">',
       '<title id="title">Aligned attention-operator displacement from stock GPT-2</title>',
       '<desc id="desc">Six heatmaps on a single zero to 22 percent scale; QK and OV for Sophontic, COCONUT and textual CoT.</desc>',
       '<rect width="865" height="640" fill="#0b1424"/>',
       '<g fill="#f0f5fa" font-family="sans-serif">',
       '<text x="38" y="46" font-size="28" font-weight="bold">Similar head drift, different weight directions</text>',
       '<text x="38" y="73" font-size="15" fill="#b6c7da">Relative Frobenius displacement from stock GPT-2 · fixed scale across checkpoints</text>']
    for i,(file,label) in enumerate([("sophontic","Sophontic"),("coconut","Foundation COCONUT"),("cot","Textual CoT")]):
        src=json.loads((a.directory/f"{file}-weight.json").read_text())
        for j,operator in enumerate(("qk","ov")):
            x=48+271*i; y=122+222*j
            b.append(f'<text x="{x}" y="{y-10}" font-size="15" font-weight="bold">{label} · {operator.upper()}</text>')
            for h in src["head_operators"]:
                l,n=h["layer"],h["head"]; value=h[operator]["relative_frobenius"]
                b.append(f'<rect x="{x+15*l}" y="{y+13*n}" width="14" height="12" fill="{color(value)}"><title>Layer {l}, head {n}: {100*value:.2f}%</title></rect>')
            b.extend([f'<text x="{x}" y="{y+172}" font-size="12">L0</text>',
                      f'<text x="{x+148}" y="{y+172}" font-size="12">L11</text>',
                      f'<text x="{x-11}" y="{y+9}" font-size="10">0</text>',
                      f'<text x="{x-17}" y="{y+152}" font-size="10">11</text>'])
    for i in range(44):
        b.append(f'<rect x="{48+5*i}" y="553" width="5" height="13" fill="{color(.22*i/43)}"/>')
    b+=['<text x="48" y="588" font-size="13">0%</text>','<text x="244" y="588" font-size="13">22%</text>',
        '<text x="316" y="566" font-size="13" fill="#b6c7da">Across columns: layers 0–11 · down rows: heads 0–11</text>',
        '<text x="48" y="614" font-size="13" fill="#b6c7da">Brightness shows how much an operator moved, not which direction it moved or what it computes.</text></g></svg>']
    a.output.write_text("\n".join(b)+"\n",encoding="utf-8")
if __name__=="__main__":
    main()

