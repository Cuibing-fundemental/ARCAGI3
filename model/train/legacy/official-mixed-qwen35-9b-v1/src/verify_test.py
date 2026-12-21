if __name__=='__main__':
    from preset_entry import dispatch
    dispatch(__file__)

from mixed_env import *
def check(stage):
    records=rows(f'results/{stage}_test.jsonl')
    ids=list(read_json(RUN/'data/coverage.json')['test_ids']);random.Random(12091).shuffle(ids)
    assert [r['key'] for r in records]==ids
    count=0
    for r in records:
        key=r['key'];ep=Play(key,*start_test(key))
        assert ep.budget==r['action_budget']
        for t in r['turns']:
            assert hx(ep.grid)==t['before'],(key,'before')
            for n in t['actions']:
                data={'action':NAMES.get(n,'MOUSE')}
                if n>=4096:
                    x,y=decode_click(n);data.update(col=x,row=y)
                ep.execute([data]);count+=1
            assert hx(ep.grid)==t['after'],(key,'after')
        assert ep.actions==r['actions'] and ep.state==r['state'] and int(ep.state=='WIN')==r['reward'],key
    return dict(episodes=len(records),actions=count,wins=sum(r['reward'] for r in records))
if __name__=='__main__':
    for stage in sys.argv[1:]:
        report=check(stage);save(f'results/{stage}_replay_check.json',report);print('Verified',stage,report,flush=True)
