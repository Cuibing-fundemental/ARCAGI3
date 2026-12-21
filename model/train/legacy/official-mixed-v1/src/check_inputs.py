from mixed_env import *
from transformers import AutoTokenizer
from collections import Counter
tok=AutoTokenizer.from_pretrained(ROOT/'models/modelscope/Qwen3.5-4B',local_files_only=True)
def length(s):
    return len(tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':s}],tokenize=True,return_dict=False,enable_thinking=False,add_generation_prompt=True))
initials={}; unstable=[];failed=[];lengths=[]
for f,(_,meta) in OFFICIAL.items():
    for i in range(len(meta['baseline_actions'])):
        key=f'{f}-official-l{i+1:02d}'
        e,g=official_start(f,i); e2,g2=official_start(f,i)
        if hx(g2)!=hx(g):unstable.append(key)
        try: copy.deepcopy(e)
        except Exception as exc:failed.append([key,str(exc)])
        initials[key]=hx(g)
        lengths.append(length(observation(g,e._available_actions,[],'')))
test_initials={k:hx(start_test(k)[1]) for k in read_json(RUN/'data/coverage.json')['test_ids']}
save('data/input_checks.json',dict(unstable=unstable,deepcopy_errors=failed,official_initials=initials,designed_initials=test_initials,
      intersecting_initials=sorted(set(initials.values())&set(test_initials.values())),official_max_initial_tokens=max(lengths)))
print('Initial observation checks',max(lengths),len(unstable),len(failed),flush=True)
