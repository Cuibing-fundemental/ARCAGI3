"""Produce known-game examples separating observed, checked and retrieved statements."""
from pathlib import Path
import json
import sys
from make_data import HERE, OUT, load
from retrieve import index
from summarize import reference_lookup,validate_claims,make_prompts


def main():
    refs=index()
    catalog={}
    prompts=[]
    answers={}
    if "--collect" in sys.argv:
        answers={r["id"]:r for r in json.loads((HERE/"results/catalog/catalog-generated.json").read_text())}
    for file in sorted((HERE/"cache").glob("official-*.npz")):
        g=file.stem.split("-")[1]
        frames,meta=load(file)
        learned=[]
        for item in make_prompts(frames,meta,"reference","test",4711):
            rid=f"log-{len(prompts):03d}"
            prompts.append(dict(id=rid,prompt=item["prompt"]))
            if answers:
                decoded=answers[rid]
                learned.append(dict(**decoded,prompt=item["prompt"],
                                    checked_claims=validate_claims(decoded["generated"],item["facts"])))
        catalog[g]=dict(**reference_lookup(frames,meta,"test",refs),outputs=learned)
    if answers:
        assert len(answers)==len(prompts)
        out=HERE/"results/catalog/checked.json"
        out.write_text(json.dumps(catalog,indent=1))
        claims=[claim for x in catalog.values() for row in x["outputs"] for claim in row["checked_claims"]]
        print("Generated excerpts",len(prompts),"Supported claims",sum(x["supported"] for x in claims),len(claims))
    else:
        (OUT/"anonymous"/"catalog.jsonl").write_text("".join(json.dumps(r)+"\n" for r in prompts))
        print("Anonymous excerpts",len(prompts))
    print("Reference matches",sum(data["retrieval_candidates"][0][1]==k for k,data in catalog.items()),len(catalog))


if __name__=="__main__":
    main()
