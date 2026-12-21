"""Render a self-contained review report from saved model generations."""
from html import escape
from pathlib import Path
import json
from make_data import HERE, OUT
from known import reference

RESULTS=HERE/"results"


def read(p):
    return json.loads(p.read_text())


def dataset(name):
    return [json.loads(l) for l in (OUT/f"{name}.jsonl").read_text().splitlines()]


def generated(folder,name):
    return {r["id"]:r["generated"] for r in read(RESULTS/folder/f"{name}-generated.json")}


def row(*items):
    return "<tr>"+"".join(f"<td>{x}</td>" for x in items)+"</tr>"


def panel(title,body):
    return f'<details><summary>{title}</summary><div class="body">{body}</div></details>'


def block(title,body,model=False):
    cls="model" if model else ""
    return f'<strong>{title}</strong><pre class="{cls}">{escape(body)}</pre>'


def render():
    tr=read(HERE/"review-strings.json")
    html=(HERE/"review-template.html").read_text()
    stats=read(RESULTS/"scores.json")["results"]
    branches=read(RESULTS/"branch_scores.json")["results"]
    manuals=read(RESULTS/"book_scores.json")["results"]
    guide=read(RESULTS/"guide_scores.json")
    summary=[]
    for name in ["base","general","base_empty","general_empty","base_swap","general_swap","empirical"]:
        m=stats[name]["mean"]
        pair=branches[name+"_normal" if name in ("base","general") else name]["mean"]
        f1=f'{manuals[name]["mean"]["f1"]:.2f}' if name in manuals else "—"
        summary.append(row(tr[name],*(f"{m[k]:.2f}" for k in ("transfer","effect","object","goal")),f'{pair["transfer"]:.2f}',f1))
    games=sorted(stats["general"]["by_game"])
    table=[]
    books=[]
    outputs={k:generated(k,"books-test") for k in ("base","general")}
    for g in games:
        base,post=[stats[k]["by_game"][g]["transfer"] for k in ("base","general")]
        cls="good" if post>=base else "bad"
        table.append(row(f'<a href="#{g}">{g.upper()}</a>',f"{base:.2f}",f"{post:.2f}",
                         f'<span class="{cls}">{post-base:+.2f}</span>',
                         *(f'{manuals[k]["by_game"][g]["f1"]:.2f}' for k in ("base","general"))))
        books.append(f'<section id="{g}"><h3>{g.upper()}<a href="#games">{tr["top"]}</a></h3>')
        for j,r in enumerate([x for x in dataset("books-test") if x["game"]==g]):
            rid=r["id"]
            details=manuals["general"]["details"][rid]
            title=f'{tr["book"]} {j+1}　 {tr["general"]} · {sum(len(v)>2 and v[2] for v in details)} / {sum(v is not None for v in r["gold"].values())} {tr["hit"]}'
            if not any(v is not None for v in r["gold"].values()):
                title=f'{tr["book"]} {j+1}　 {tr["unknown"]}'
            cards=[]
            for model in ["base","general"]:
                lines=[]
                for v in manuals[model]["details"][rid]:
                    if len(v)==2:
                        lines.append(escape(v[0])+" · "+tr["invalid" if v[1]=="invalid" else "unknown"])
                    else:
                        key,_,ok,(a,n),held=v
                        color="good" if ok else "bad"
                        mark=tr["hit" if ok else "miss"]
                        lines.append(f'<span class="{color}">{escape(key)} · {mark}</span>　{tr["evidence"]} {a}/{n}　{tr["held"]} {held:.0%}')
                audit="<br>".join(lines) or tr["unparsed"]
                cards.append("<div>"+block(tr[model],outputs[model][rid],model=="general")+f"<small>{audit}</small></div>")
            body='<div class="pair">'+"".join(cards)+"</div>"
            body+=block(tr["observed"],r["prompt"].split("Observed steps:\n")[-1])
            books.append(panel(title,body))
        books.append("</section>")
    aided=read(RESULTS/"assisted.json")
    known=[]
    guides={k:generated(k+"-long","known") for k in ("base","known")}
    facts=read(HERE/"knowledge.json")
    for r in dataset("guide-test"):
        g=r["game"]
        rid=r["id"]+"-full"
        pred=guide["known"]["by_game"]["full"][g]["pred"]
        title=g.upper()+"　"+tr["nearest"]+" · "+(pred or tr["tie"]).upper()
        body='<div class="pair">'+block(tr["base"],guides["base"][rid])+block(tr["known"],guides["known"][rid],True)+"</div>"
        extra=aided["by_game"][g]
        extra_title=tr["retrieved"]+" · "+extra["retrieved"].upper()+"　"+tr["with_example"]+" · "+(extra["pred"] or tr["tie"]).upper()
        body+=block(extra_title,extra["text"],True)
        body+=block(tr["reference"],reference(facts[g]))+block(tr["sample"],r["prompt"])
        known.append(panel(title,body))
    catalog=[]
    entries=read(RESULTS/"catalog/checked.json")
    for g,entry in sorted(entries.items()):
        guessed=entry["retrieval_candidates"][0][1]
        color="good" if g==guessed else "bad"
        title=f'{g.upper()}　{tr["retrieved"]} · <span class="{color}">{guessed.upper()}</span>'
        body=block(tr["lookup"],"\n".join(entry["retrieved_reference_only"]))
        for k,excerpt in enumerate(entry["outputs"],1):
            body+=block(f'{tr["checking"]} {k}',excerpt["generated"],True)
            evidence=[]
            for item in excerpt["checked_claims"]:
                label=tr["hit" if item["supported"] else "miss"]
                a,b=item["evidence"]
                evidence.append(f'{escape(item["control"])} · {label} · {tr["evidence"]} {a}/{b}')
            body+="<small>"+"<br>".join(evidence)+"</small>"
        catalog.append(panel(title,body))
    ablations=[]
    for cond in ("full","events","palette","actions"):
        ablations.append(row(tr[cond],*(str(round(guide[k]["mean"][cond][field]/4))+" / 25" for k,field in
                                        [("base","nearest"),("known","nearest"),("known","verbatim")])))
    html=html.replace("[[assisted_count]]",str(aided["summary"]["pred"]))
    for tag,lines in dict(summary_rows=summary,game_rows=table,books=books,catalog=catalog,known=known,ablations=ablations).items():
        html=html.replace("[["+tag+"]]","\n".join(lines))
    assert html.count("<details>")==122 and "[[" not in html
    (HERE/tr["title"]).write_text(html,encoding="utf-8")


if __name__=="__main__":
    render()
