"""Run stateless local Ollama inference. Cache raw prompts and replies for audit."""
import argparse
import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "http://127.0.0.1:11574/api/"
MODELS = ["qwen3:8b", "gemma2:9b"]
INTRO = ("In an anonymous grid game each action changes a 64x64 screen of indexed colors. "
         "Screen previews sample an 8x8 grid (hexadecimal color digits; rows separated by /). "
         "Coordinates increase right and down. Color counts and centers use the full screen, "
         "including any level transition. If a color vanishes its center neither increases nor decreases. "
         "Key labels are arbitrary and consistent within this game.")


def api(path, body=None):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=360) as response:
        return json.load(response)


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def render(rows, prefix):
    boards = {}
    for r in rows:
        boards.setdefault(r["frame"], (prefix + str(len(boards) + 1), r["screen"]))
    content = ["Screen " + tag + " = " + screen for tag, screen in boards.values()]
    levels = {}
    for i, r in enumerate(rows, 1):
        tag = boards[r["frame"]][0]
        heading = ""
        if prefix=="D":
            episode=levels.setdefault(r["level"],len(levels)+1)
            heading=f'Trace {episode}, step {r["step"]+1}, '
        content.append(f'{i}. {heading}{tag}{r["metric"]}; {r["text"]}')
    return "\n".join(content)


def invoke(model, prompt, count=0):
    payload = dict(model=model,messages=[{"role":"user","content":prompt}],stream=False,keep_alive="15m",
                   options=dict(temperature=0,seed=173,num_ctx=4096,num_predict=120 if count else 180,repeat_penalty=1))
    if model.startswith("qwen3"):
        payload["think"] = False
    if count:
        payload["format"] = {"type":"object","properties":{"answers":{"type":"array","items":{"type":"string","enum":["Y","N"]},
                             "minItems":count,"maxItems":count}},"required":["answers"],"additionalProperties":False}
    reply = api("chat", payload)
    result = reply["message"]["content"].strip()
    if not result or reply["prompt_eval_count"] + payload["options"]["num_predict"] >= 4096:
        raise ValueError(f"Empty or oversized response: {reply.get('prompt_eval_count')}")
    if count:
        answer = json.loads(result)["answers"]
        if len(answer) != count or not set(answer) <= {"Y","N"}:
            raise ValueError("Invalid response shape: " + result)
    else:
        answer = " ".join(result.split()[:100])
    return dict(prompt=prompt,raw=reply,answer=answer,options=payload["options"])


def path_for(model, stem, condition):
    return HERE / "results" / model.replace(":","-") / stem / (condition + ".json")


def run(model, phase):
    prefix = model.replace(":","-")
    info = {"models":api("tags"),"version":api("version"), "show":api("show",{"model":model})}
    save(HERE / "results" / (prefix+"-runtime.json"), info)
    items = sorted((HERE / "items").glob("*.json"))
    if len(items) != 38:
        raise ValueError("Incomplete inventory")
    for path in items:
        data = json.loads(path.read_text())
        if not data["test"]:
            continue
        examples = render(data["support"], "D")
        test = render(data["test"], "Q")
        def condition(name, prompt, count):
            file = path_for(model,path.stem,name)
            if file.exists():
                previous = json.loads(file.read_text())
                if previous["prompt"] != prompt:
                    raise ValueError("Cached prompt mismatch")
                return previous
            result = invoke(model,prompt,count)
            save(file,result)
            print(model,path.stem,name,result["raw"]["eval_count"],flush=True)
            return result
        def answer(name, material):
            prompt = (INTRO + "\n" + material + "\nQueries from other levels:\n" + test +
                      "\nFor every numbered query, predict whether its statement is true after the specified action. "
                      "Return the JSON object with one answer per query in order: Y for true, N for false.")
            condition(name, prompt, len(data["test"]))
        if phase == "author":
            prompt = (INTRO + "\nWrite an English rulebook (at most 100 words) to enable someone who cannot see "
                      "these demonstrations to predict action effects in new levels. Specify action conditions, "
                      "color numbers, directions of change and exceptions when demonstrated. "
                      "You will not see the test questions.\nObserved transitions:\n" + examples)
            condition("summary",prompt,0)
            answer("none","No game-specific information is available.")
            answer("direct","Observed transitions:\n" + examples)
        else:
            for author in MODELS:
                book = json.loads(path_for(author,path.stem,"summary").read_text())["answer"]
                answer("book-"+author.replace(":","-"),"Another player's rulebook:\n" + book)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS+["both"])
    p.add_argument("phase",choices=["author","reader","all"])
    args = p.parse_args()
    if args.model == "both" and args.phase == "all":
        pending = list(MODELS)
        order = []
        while pending:
            installed = {m["name"] for m in api("tags")["models"]}
            ready = next((m for m in pending if m in installed), None)
            if ready is None:
                time.sleep(10)
                continue
            run(ready,"author")
            order.append(ready)
            pending.remove(ready)
        for reader in reversed(order):
            run(reader,"reader")
        from score import main
        main()
    else:
        run(args.model,args.phase)
