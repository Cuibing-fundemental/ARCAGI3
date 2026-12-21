"""Run two local gradient workers over disjoint microbatches of one original batch."""
import os
import sys
import argparse
import datetime

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("actions","cot"))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    rank=int(os.environ["LOCAL_RANK"])
    count=int(os.environ["WORLD_SIZE"])
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices))==len(devices)==count==2
    os.environ["CUDA_VISIBLE_DEVICES"]=devices[rank]
    os.environ["GLOO_SOCKET_IFNAME"]="lo"
    import torch
    import torch.distributed as dist
    from train9 import train
    assert torch.cuda.device_count()==1
    dist.init_process_group("gloo",timeout=datetime.timedelta(minutes=45))
    try:
        if args.smoke:
            from sanity9 import test_parallel
            test_parallel()
        else:
            train(args)
    finally:
        dist.destroy_process_group()

if __name__=="__main__":
    main()
