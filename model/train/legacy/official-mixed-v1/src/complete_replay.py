from mixed_env import *
from anchors import make
import pyarrow.parquet as pq
def aid(v):
    if str(v)=='RESET':return 0
    return int(str(v).removeprefix('ACTION'))
def repair():
    anchors=read_json(RUN/'data/anchors.json')
    paths=read_json(RUN/'data/official_paths.json')
    all_rows=rows('data/sft.jsonl')
    for key in [k for k,v in anchors.items() if not v['verified']]:
        family,_,num=key.split('-');target=int(num[1:])-1
        best=None
        for file in sorted((RUN/'data/human').glob('*.parquet')):
            parquet=pq.ParquetFile(file)
            if family not in parquet.read(columns=['env'])['env'].to_pylist():continue
            for batch in parquet.iter_batches(batch_size=1,columns=['env','guid','game_id','trajectory']):
                r=batch.to_pylist()[0]
                if r['env']!=family:continue
                traj=json.loads(r['trajectory']); seg=[]
                for curr,nxt in zip(traj,traj[1:]):
                    state,after=curr['data'],nxt['data'];inp=after['action_input'];a=aid(inp['id'])
                    if state['levels_completed']!=target or not a or state['state']!='NOT_FINISHED' or state['guid']!=after['guid']:
                        seg=[];continue
                    n=encode_move(a,inp['data']);seg.append((state,n))
                    if after['levels_completed']>target or after['state']=='WIN':
                        first=hx(seg[0][0]['frame'][-1])
                        if first==anchors[key]['initial_frame'] and (not best or len(seg)<len(best[1])):
                            ref=dict(guid=r['guid'],recording_game_id=r['game_id'],length=len(seg),actions=[v for _,v in seg],initial_frame=first)
                            _,checked=make((key,ref))
                            if checked['verified']:best=(ref,seg,checked)
                        seg=[]
                    if after['state']=='GAME_OVER':seg=[]
        if best:
            ref,seg,checked=best
            indices=sorted(set(np.linspace(0,len(seg)-1,min(len(seg),12)).round().astype(int)))
            replacement=[]
            for j in indices:
                s,n=seg[j];g=s['frame'][-1]
                valid=[aid(a) for a in s['available_actions']]
                assert (6 if n>=4096 else n) in valid
                replacement.append(dict(key=key,step=int(j),action=n,code=native_code(n),
                    observation=observation(np.asarray(g,dtype=np.uint8),valid,ref['actions'][max(0,j-6):j],'OK' if j else ''),frame=hx(g)))
            pos=next(i for i,r in enumerate(all_rows) if r['key']==key)
            all_rows=[r for r in all_rows if r['key']!=key]
            all_rows[pos:pos]=replacement
            paths[key]=ref;anchors[key]=checked
            print('Replaced with native verified human path',key,ref['length'],flush=True)
        else:print('No alternative path',key,flush=True)
    temp=RUN/'data/sft.repaired.tmp';temp.write_text(''.join(json.dumps(r)+'\n' for r in all_rows));temp.replace(RUN/'data/sft.jsonl')
    save('data/anchors.json',anchors);save('data/official_paths.json',paths)
if __name__=='__main__':repair()
