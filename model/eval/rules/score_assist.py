"""Compare retrieval and assisted decoding without using them for training."""
from score_guide import overlap,reference
from make_data import HERE
import json

P=HERE/"results"


def main():
    data=json.loads((P/"assist/assist-generated.json").read_text())
    ranking=json.loads((P/"retrieval.json").read_text())
    refs={g:reference(v) for g,v in json.loads((HERE/"knowledge.json").read_text()).items()}
    assert len(data)==len(ranking)==len(refs)==25
    results={}
    for item in data:
        info=ranking[item["id"]]
        g=info["true"]
        text=item["generated"]
        scores=sorted([(overlap(text,v),k) for k,v in refs.items()],reverse=True)
        pred=scores[0][1] if scores[0][0]>scores[1][0] else None
        results[g]=dict(pred=pred,retrieved=info["nearest"],verbatim=text==refs[g],text=text,
                        token_f1=overlap(text,refs[g]),complete=item["complete"])
    summary={k:sum(r[k]==g for g,r in results.items()) for k in ["pred","retrieved"]}
    summary.update({k:sum(r[k] for r in results.values()) for k in ["verbatim","complete"]})
    print(summary)
    print("Mismatches",[(g,r["pred"]) for g,r in results.items() if g!=r["pred"]])
    (P/"assisted.json").write_text(json.dumps(dict(summary=summary,by_game=results),indent=2))


if __name__=="__main__":
    main()
