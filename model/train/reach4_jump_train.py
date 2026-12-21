"""Train the announced 4B controls. Use stride search for all new evaluations, including validation."""
import argparse
from pathlib import Path
import os
from reach4_jump import EXTRA,sha,save,read_json,dev,weight
from reach4_learning import TRAIN


def setup(tag):
    assert tag in EXTRA
    cfg=dict(stage=tag,first=1,jump=5,linear=1,order="first_failure",target="development",
        runner=sha(Path(__file__)),search=sha(Path(__file__).with_name("reach4_jump.py")))
    return cfg


def main(tag):
    import torch
    import reach4_train
    from reach4_infer import Driver
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    cfg=setup(tag)
    dest=TRAIN/tag
    config=dest/"jump.json"
    if config.is_file():assert read_json(config)==cfg
    else:
        assert not (dest/"selection.json").exists()
        save(config,cfg)
    # The inner optimization and sampled training trajectories remain exactly as specified.
    def validation_search(p,place):
        p.model.eval()
        return dev(Driver(p),place)
    reach4_train.evaluate_dev=validation_search
    if tag=="bonus":
        from reach4_bonus import experiment
        experiment()
    elif tag=="credit":
        from reach4_credit import drive
        drive()
    else:
        from reach4_seeds import train
        train(tag)
    sel=read_json(dest/"selection.json")
    assert sha(weight(tag)/"adapter_model.safetensors")==sel["sha256"]
    for c in sel["candidates"]:
        validation=read_json(dest/c["tag"]/"development.json")
        assert validation["strategy"]=="1,+5,+1"
    print("Finished training with jump validation",tag,sel["tag"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=EXTRA)
    main(p.parse_args().stage)
