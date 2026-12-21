"""Read-only acceptance audit; write only the audit and its Chinese report."""
import collections
import json
from pathlib import Path
import time
from pipeline_new.common import file_hash, read_json, write_json
from pipeline_new.store import Store

root=Path.cwd();state=read_json(root/'.local/flash_autonomous_state.json');store=Store(root/'.local')
task=store.task(state['task_id']);heads=store.heads(state['project_id'])
assert task['status']=='complete', task.get('error')
assert set(heads)==set('1234567')
assert all(h['status']=='complete' and h['task_id']==task['id'] for h in heads.values())
assert all(heads[str(i)]['origin']=='api_agent' for i in range(1,6))
assert not state['human_artifact_interventions']
assert all(file_hash(root/name)==expected for name,expected in state['pipeline_manifest'].items()), 'Pipeline changed during trial'
for head in heads.values():
    assert all(file_hash(Path(head['directory'])/name)==expected for name,expected in head['hashes'].items())
work={k:Path(h['directory']) for k,h in heads.items()}
search=read_json(work['6']/'search_results.json')['results'];replay=read_json(work['7']/'replay_results.json')
assert len(search)==15 and all(row['status']=='candidate' for row in search)
assert len(replay['levels'])==15 and all(row['status']=='solved' for row in replay['levels'])
assert len(replay['campaigns'])==3 and all(row['levels_completed']==5 and row['status']=='passed' and row['reset']=='passed' for row in replay['campaigns'])
assert all(set(row['required_rules'])<=set(row['triggered_rules']) for row in search)
events=[];cursor=0
while rows:=store.events(task['id'],cursor):
    events.extend(rows);cursor=rows[-1]['id']
errors=[{k:e.get(k) for k in ['id','time','stage','tool','error']} for e in events if e['kind']=='tool_error']
repairs=[e for e in events if e['kind']=='automatic_repair']
probe_history=[]
for attempt in task['attempts']:
    if attempt['stage']!=5:
        continue
    for output in sorted((Path(attempt['directory'])/'checks').glob('*.output.txt')):
        rows=[]
        for line in output.read_text(errors='replace').splitlines():
            try:
                item=json.loads(line)
                if isinstance(item,dict) and {'level_id','status','reason','max_seconds'}<=item.keys():
                    rows.append(item)
            except ValueError:
                pass
        if len(rows)==15:
            probe_history.append({'output':str(output),'accepted':sum(r['status']=='candidate' for r in rows),'levels':rows})
for row in search:
    data=(work['6']/row['actions_file']).read_bytes()
    assert len(data)==row['solution_depth'] and all(1<=a<=6 for a in data)
result={'project_id':state['project_id'],'task_id':task['id'],'model':state['model'],
        'human_artifact_interventions':[], 'pipeline_unchanged':True,'levels':search,'campaigns':replay['campaigns'],
        'tool_errors':errors,'automatic_repairs':repairs,'probe_history':probe_history,'usage':task['usage'],
        'search_seconds':sum(row['elapsed_seconds'] for row in search), 'directories':{k:str(v) for k,v in work.items()}}
write_json(root/'.local/flash_autonomous_results.json',result)
report=root/'docs/LS20_FLASH_AUTONOMOUS_2026-11-17.md'
text=report.read_text(encoding='utf-8-sig');text=text.split('## 当前结果')[0]
text+='## 最终结果\n\n本轮 **15/15 张地图通过独立 BFS 和真实 ARC 引擎逐关回放；A/B/C 各五关连续通关并通过 RESET**。七个阶段均来自同一个连续任务，无人工修改生成产物或注入修复反馈，运行期间实现快照未改变。\n\n'
text+=f"模型工具错误共 {len(errors)} 次，跨阶段自动回退共 {len(repairs)} 次。工具错误包括探测脚本和检查失败，不等于地图失败次数。正式搜索累计耗时 {result['search_seconds']:.6f} 秒。\n\n"
if probe_history:
    text+='发布前搜索通过数依次为：'+ ' → '.join(str(item['accepted'])+'/15' for item in probe_history)+'。失败地图由 Flash 在第五步内自动修复；全部通过后才允许发布。\n\n'
if not repairs:
    text+='本轮的实际修复发生在前五步 Agent 工具反馈循环内；第六、七步直接通过。因此本轮证明了完整无人干预流程，但没有实测触发第六、七步向前回退；该分支由故障注入回归覆盖。\n\n'
text+='| 教学阶段 | A 解长 | B 解长 | C 解长 |\n| --- | ---: | ---: | ---: |\n'
for stage in read_json(work['4']/'curriculum.json')['stages']:
    depths={row['variant']:row['solution_depth'] for row in search if row['stage_id']==stage['id']}
    text+=f"| {stage['id']} | {depths['A']} | {depths['B']} | {depths['C']} |\n"
text+='\n## 结论边界\n\n这是单次 LS20 运行结果，不能据此估计稳定成功率。机制覆盖依据本轮第一步生成的规则及第二步游戏实现，不代表已经独立证明自然语言规则提取完整、与原游戏逐行为一致，或教学效果有效。统一事件接口消除了两套实现，但仍需独立负面用例防止机制分支本身解释错误。\n\n'
text+='完整日志与逐关路径索引见 `.local/flash_autonomous_results.json`；未修改旧的人工修复项目。\n'
report.write_text(text,encoding='utf-8')
print(json.dumps({'status':'verified','levels':len(search),'campaigns':len(replay['campaigns']),'tool_errors':len(errors),'automatic_repairs':len(repairs),'search_seconds':result['search_seconds']}))


