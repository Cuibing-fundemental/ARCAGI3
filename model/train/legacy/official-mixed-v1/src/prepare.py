from mixed_env import *
from collections import defaultdict
import pyarrow.parquet as pq
try:
    import orjson
    loads=orjson.loads
except ImportError:
    loads=json.loads
def action_id(value):
    if isinstance(value,str):
        if value=='RESET':return 0
        value=value.removeprefix('ACTION')
    return int(value)
files=sorted((RUN/'data/human').glob('*.parquet'))
assert len(files)==7
winners=defaultdict(list)
for file in files:
    for row in pq.ParquetFile(file).read(columns=['env','guid','won','total_actions','game_id','states']).to_pylist():
        if 'WIN' in row['states']: winners[row['env']].append((row['total_actions'],row['guid']))
assert set(winners)==set(OFFICIAL)
selected={guid for group in winners.values() for _,guid in sorted(group)[:2]}
best={}
for file in files:
    print('Reading',file,flush=True)
    for batch in pq.ParquetFile(file).iter_batches(batch_size=1,columns=['env','guid','trajectory','game_id']):
        row=batch.to_pylist()[0]
        if row['guid'] not in selected: continue
        family=row['env'];replay=loads(row['trajectory'])
        hist=[];segment=[]
        for raw,next_raw in zip(replay,replay[1:]):
            prev,after=raw['data'],next_raw['data'];inp=after['action_input'];action=action_id(inp['id'])
            level=prev['levels_completed']
            if not action or prev['state']!='NOT_FINISHED' or prev['guid']!=after['guid']:
                hist=[];segment=[];continue
            n=encode_move(action,inp['data'])
            segment.append((prev,n,hist[-6:],after))
            hist.append(n)
            if after['levels_completed']>level or after['state']=='WIN':
                key=f'{family}-official-l{level+1:02d}'
                if level<len(OFFICIAL[family][1]['baseline_actions']) and (key not in best or len(segment)<best[key]['length']):
                    indices=sorted(set(np.linspace(0,len(segment)-1,min(len(segment),12)).round().astype(int)))
                    samples=[]
                    for j in indices:
                        state,code,recent,_=segment[j]
                        valid=[action_id(a) for a in state['available_actions']]
                        assert (6 if code>=4096 else code) in valid,(key,code,valid)
                        grid=np.array(state['frame'][-1],dtype=np.uint8); assert grid.shape==(64,64)
                        samples.append(dict(key=key,step=int(j),action=code,code=native_code(code),
                            observation=observation(grid,valid,recent,'OK' if j else ''),frame=hx(grid)))
                    best[key]=dict(guid=row['guid'],recording_game_id=row['game_id'],length=len(segment),
                                  actions=[a[1] for a in segment],samples=samples,
                                  initial_frame=hx(segment[0][0]['frame'][-1]))
                hist=[];segment=[]
            if after['state']=='GAME_OVER':hist=[];segment=[]
    del batch
keys=[f'{f}-official-l{i+1:02d}' for f,(_,meta) in OFFICIAL.items() for i in range(len(meta['baseline_actions']))]
assert set(keys)==set(best),(len(best),set(keys)-set(best))
sft=[s for k in keys for s in best[k].pop('samples')]
(RUN/'data/sft.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in sft))
save('data/official_paths.json',best)
print('Ready',len(best),'levels',len(sft),'SFT examples',flush=True)
