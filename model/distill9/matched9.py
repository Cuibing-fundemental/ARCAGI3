"""Frozen epoch-matched sensitivity check. This never changes the selected weights."""
from common9 import OUT, check, student, sha, read_json
from evaluate9 import evaluate

if __name__=="__main__":
    check()
    selected=read_json(OUT/"train/cot/selection.json")["chosen"]
    other=read_json(OUT/"train/actions/selection.json")
    epoch=selected["epoch"]
    path=OUT/"train/actions"/f"epoch{epoch}"
    assert other["chosen"]["epoch"]!=epoch
    assert sha(path/"adapter_model.safetensors")==other["candidates"][epoch-1]["sha"]
    evaluate(student(path),path,f"matched-e{epoch}","test")
