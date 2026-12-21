"""Low-compute policy controls with identical click proposals and budgets."""
from world import HERE, save
from play import evaluate

if __name__=="__main__":
    for arm in ("nearest","random"):
        out=HERE/"runs/controls"/arm
        for tail in (0,1,3,5):
            evaluate(arm,{},out,tail=tail)
