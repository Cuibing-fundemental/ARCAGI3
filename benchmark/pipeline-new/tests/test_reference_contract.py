"""Cross-game checks for source preservation and decision-relevant rendering."""
import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from pipeline_new.common import read_json, write_json
from pipeline_new.reference_contract import (SCHEMA, capture, capture_tool, validate_capture,
    check_parameters, check_frames, compare_frame, contract)
from pipeline_new.rendering import render_reference
from pipeline_new.visual_assets import stage1_files

SOURCE = '''from arcengine import ARCBaseGame, Camera, Level, Sprite
from arcengine.interfaces import RenderableUserDisplay
class Display(RenderableUserDisplay):
    def __init__(self, game): self.game = game
    def render_interface(self, frame):
        frame[60, :self.game.energy] = 11
        return frame
class Original(ARCBaseGame):
    def __init__(self):
        self.energy = 24
        super().__init__('source-fixture', [Level([Sprite([[9, -1], [0, 9]],
            name='actor', x=37, y=12, rotation=90, mirror_lr=True)], grid_size=(64,64),
            data={'tint':9, 'energy':24, 'veil':True, 'node_order':['a','z']})],
            camera=Camera(interfaces=[Display(self)]), available_actions=[3,4])
    def on_set_level(self, level):
        self.energy=level.get_data('energy')
        level.get_sprites()[0].color_remap(9,level.get_data('tint'))
    def step(self): self.complete_action()
'''


@dataclass
class State:
    tint: int = 9
    energy: int = 24
    def to_json(self): return {'tint':self.tint, 'energy':self.energy}


class Domain:
    def initial_game(self, level, seed):
        return State(level['settings']['tint'],level['settings']['energy'])
    def serialize_state(self, state): return state.to_json()


class ReferenceContractTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        source=self.root/'source';source.mkdir();(source/'original.py').write_text(SOURCE)
        self.work=self.root/'stage1';self.work.mkdir()
        self.ctx={'stage':1,'work':str(self.work),'source_root':str(source),
                  'reference_preview':True,'require_reference_contract':True,
                  'inputs':{'1':str(self.work),'2':str(self.root/'stage2')}}
        capture_tool(self.ctx,'original.py','Original')
        self.snapshot=read_json(self.work/'source_snapshot.json')['maps'][0]
        declarations={key:{'description':'Fixture parameter meaning',
            'initial':key in {'tint','energy'},'visual':key in {'tint','energy'}}
            for key in self.snapshot['parameters']}
        self.plan={'schema_version':SCHEMA,'parameters':declarations,'probes':[
            {'id':'actor-tint','map_id':'level_1','description':'Change the actor identity color',
             'region':[37,12,39,14],'source_data':{'tint':7}},
            {'id':'partial-budget','map_id':'level_1','description':'Intermediate remaining resource, same maximum',
             'region':[0,60,32,61],'parameters':['energy'],'source_attributes':{'/energy':11}}]}
        write_json(self.work/'presentation_contract.json',self.plan)
        self.maps=SimpleNamespace(maps=[SimpleNamespace(id='level_1',data={'reference':self.snapshot})])
        validate_capture(self.ctx,self.maps)
        self.level={'id':'logical-graph','settings':copy.deepcopy(self.snapshot['parameters']),
                    'reference':copy.deepcopy(self.snapshot)}
        self.rows=[{'source_id':'level_1','map':self.level}]
        bindings={key:{'map_path':'/settings/'+key} for key in self.snapshot['parameters']}
        for key in ('tint','energy'):bindings[key]['state_path']='/'+key
        self.bindings={'schema_version':SCHEMA,'maps':{'level_1':bindings},'probes':{
            'actor-tint':{'map_updates':{'/settings/tint':7}},
            'partial-budget':{'state_updates':{'energy':11}}}}
        write_json(self.root/'stage2/reference_bindings.json',self.bindings)

    def tearDown(self): self.temp.cleanup()

    def test_capture_preserves_non_grid_parameters_transforms_and_native_pixels(self):
        self.assertEqual(self.snapshot['parameters']['node_order'],['a','z'])
        sprite=self.snapshot['instances'][0]
        self.assertEqual((sprite['x'],sprite['y'],sprite['rotation'],sprite['mirror_lr']),(37,12,90,True))
        frame=render_reference(self.snapshot)
        expected=read_json(self.work/'source_frames.json')['maps'][0]['pixels']
        self.assertEqual(frame[:60],expected[:60])
        self.assertIn(0,[value for row in frame for value in row])

    def test_second_game_uses_unrelated_names_and_metadata(self):
        source=Path(self.ctx['source_root'])/'other.py'
        source.write_text(SOURCE.replace("'tint'","'node_kind'").replace("'energy'","'fuel'")
                          .replace("'veil'","'occlusion'").replace("'node_order'","'route'"))
        other={**self.ctx,'work':str(self.root/'other')}
        capture_tool(other,'other.py','Original')
        result=read_json(self.root/'other/source_snapshot.json')['maps'][0]
        self.assertEqual(set(result['parameters']),{'node_kind','fuel','occlusion','route'})

    def test_multiple_removals_use_stable_captured_instance_indices(self):
        source=Path(self.ctx['source_root'])/'multiple.py'
        source.write_text(SOURCE.replace(')], grid_size',
            "), Sprite([[7]], name='other', x=50, y=20)], grid_size"))
        _,frames=capture(self.ctx,{'module':'multiple.py','factory':'Original'},[
            {'id':'remove-two','map_id':'level_1','source_sprites':[{'index':0,'remove':True},{'index':1,'remove':True}]}])
        colors={value for row in frames['probes'][0]['pixels'] for value in row}
        self.assertNotIn(9,colors);self.assertNotIn(7,colors)

    def test_stage_one_rejects_parameter_or_instance_loss(self):
        self.maps.maps[0].data['reference']=copy.deepcopy(self.snapshot)
        self.maps.maps[0].data['reference']['parameters'].pop('tint')
        with self.assertRaisesRegex(ValueError,'complete captured layout'):validate_capture(self.ctx,self.maps)
        self.maps.maps[0].data['reference']=copy.deepcopy(self.snapshot)
        self.maps.maps[0].data['reference']['instances'][0]['x']-=4
        with self.assertRaisesRegex(ValueError,'complete captured layout'):validate_capture(self.ctx,self.maps)

    def test_stage_two_rejects_defaults_visibility_loss_and_inert_archive_bindings(self):
        ctx={**self.ctx,'stage':2,'work':str(self.root/'stage2')}
        check_parameters(ctx,Domain(),self.rows)
        for key,value in [('tint',0),('veil',False)]:
            rows=copy.deepcopy(self.rows);rows[0]['map']['settings'][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'parameter mismatch'):
                check_parameters(ctx,Domain(),rows)
        self.bindings['maps']['level_1']['tint']['map_path']='/reference/parameters/tint'
        write_json(self.root/'stage2/reference_bindings.json',self.bindings)
        with self.assertRaisesRegex(ValueError,'active logical fields'):check_parameters(ctx,Domain(),self.rows)

    def test_initial_state_is_checked_independently_of_correct_archived_values(self):
        class WrongDomain(Domain):
            def initial_game(self, level, seed):return State(0,24)
        ctx={**self.ctx,'stage':2,'work':str(self.root/'stage2')}
        with self.assertRaisesRegex(ValueError,'initial state mismatch'):
            check_parameters(ctx,WrongDomain(),self.rows)

    def test_visual_parameter_requires_a_real_regional_source_contrast(self):
        self.plan['probes'][0]['region']=[0,0,2,2]
        write_json(self.work/'presentation_contract.json',self.plan)
        with self.assertRaisesRegex(ValueError,'does not change its declared region'):
            validate_capture(self.ctx,self.maps)

    def test_nonvisual_label_cannot_hide_a_visibly_causal_parameter(self):
        self.plan['parameters']['tint']['visual']=False
        self.plan['probes']=[probe for probe in self.plan['probes'] if probe['id']!='actor-tint']
        write_json(self.work/'presentation_contract.json',self.plan)
        with self.assertRaisesRegex(ValueError,'nonvisual actually change'):
            validate_capture(self.ctx,self.maps)

    def test_frozen_initial_frame_cannot_pass_dynamic_resource_probe(self):
        frames=read_json(self.work/'source_frames.json')['maps']
        before=frames[0]['pixels']
        class FrozenAdapter:
            @staticmethod
            def create_adapter(domain, levels, seed):
                return SimpleNamespace(get_state=lambda:domain.initial_game(levels[0],seed),
                    render_state=lambda state,level:[[state.tint if value==9 else value for value in row] for row in before])
        ctx={**self.ctx,'stage':3,'work':str(self.root/'stage3')}
        outputs=[{'source_id':'level_1','pixels':before}]
        with self.assertRaisesRegex(ValueError,'visual mismatch: partial-budget'):
            check_frames(ctx,Domain(),FrozenAdapter,self.rows,outputs)

    def test_explicit_identity_encoding_is_game_independent(self):
        ctx={**self.ctx,'stage':2,'work':str(self.root/'stage2')}
        self.rows[0]['map']['settings']['tint']=0
        self.bindings['maps']['level_1']['tint'].update(map_values={'0':9,'1':7},state_values={'0':9,'1':7})
        self.bindings['probes']['actor-tint']['map_updates']['/settings/tint']=1
        write_json(self.root/'stage2/reference_bindings.json',self.bindings)
        check_parameters(ctx,Domain(),self.rows)

    def test_stage_two_rejects_wrong_probe_values_before_rendering(self):
        ctx={**self.ctx,'stage':2,'work':str(self.root/'stage2')}
        self.bindings['probes']['actor-tint']={'map_updates':{'/settings/tint':3},'state_updates':{'tint':4}}
        write_json(self.root/'stage2/reference_bindings.json',self.bindings)
        with self.assertRaises(ValueError) as caught:check_parameters(ctx,Domain(),self.rows)
        message=str(caught.exception)
        self.assertIn('probe actor-tint/tint',message)
        self.assertIn('expected=7, observed=3',message)
        self.assertIn('expected=7, observed=4',message)

    def test_stage_two_checks_probe_structure_and_attribute_changes(self):
        ctx={**self.ctx,'stage':2,'work':str(self.root/'stage2')}
        for binding in ({'map_updates':{'/reference/parameters/tint':7}},
                        {'state_updates':{'nonexistent':1}}):
            self.bindings['probes']['actor-tint']=binding
            write_json(self.root/'stage2/reference_bindings.json',self.bindings)
            with self.subTest(binding=binding),self.assertRaisesRegex(ValueError,'probe binding failed'):
                check_parameters(ctx,Domain(),self.rows)

    def test_parameter_diagnostics_report_all_mismatches_and_extra_keys(self):
        ctx={**self.ctx,'stage':2,'work':str(self.root/'stage2')}
        self.rows[0]['map']['settings'].update(tint=0,energy=12)
        self.bindings['maps']['level_1']['invented']={'map_path':'/settings/invented'}
        write_json(self.root/'stage2/reference_bindings.json',self.bindings)
        with self.assertRaises(ValueError) as caught:check_parameters(ctx,Domain(),self.rows)
        message=str(caught.exception)
        self.assertIn("extra=['invented']",message)
        self.assertIn('expected=9, observed=0',message)
        self.assertIn('expected=24, observed=12',message)

    def test_stage_two_requires_every_declared_probe(self):
        ctx={**self.ctx,'stage':2,'work':str(self.root/'stage2')}
        self.bindings['probes'].pop('actor-tint')
        write_json(self.root/'stage2/reference_bindings.json',self.bindings)
        with self.assertRaisesRegex(ValueError,"missing=\\['actor-tint'\\]"):
            check_parameters(ctx,Domain(),self.rows)

    def test_source_snapshot_cannot_self_certify_modified_parameters(self):
        snapshot=read_json(self.work/'source_snapshot.json');snapshot['maps'][0]['parameters']['veil']=False
        write_json(self.work/'source_snapshot.json',snapshot)
        with self.assertRaisesRegex(ValueError,'independent source capture'):
            validate_capture(self.ctx,self.maps)

    def test_correct_current_state_renderer_passes_initial_and_region_checks(self):
        class Adapter:
            @staticmethod
            def create_adapter(domain,levels,seed):
                def render(state,level):
                    reference=copy.deepcopy(level['reference'])
                    reference['instances'][0]['pixels']=[[state.tint,-1],[0,state.tint]]
                    frame=render_reference(reference)
                    frame[60][:state.energy]=[11]*state.energy
                    return frame
                return SimpleNamespace(get_state=lambda:domain.initial_game(levels[0],seed),render_state=render)
        frames=read_json(self.work/'source_frames.json')['maps']
        ctx={**self.ctx,'stage':3,'work':str(self.root/'stage3')}
        result=check_frames(ctx,Domain(),Adapter,self.rows,[{'source_id':'level_1','pixels':frames[0]['pixels']}])
        self.assertTrue(result['original_pixel_parity_checked'])
        self.assertEqual(result['source_visual_probes'],2)

    def test_source_frames_are_not_projected_to_later_model_inputs(self):
        self.assertIn('source_snapshot.json',stage1_files(self.ctx))
        self.assertNotIn('source_frames.json',stage1_files(self.ctx))
        with self.assertRaisesRegex(ValueError,'only in stage one'):
            capture_tool({**self.ctx,'stage':2},'original.py','Original')

    def test_native_frame_check_rejects_palette_and_position_changes(self):
        frame=read_json(self.work/'source_frames.json')['maps'][0]['pixels'];bad=copy.deepcopy(frame)
        bad[0][0]=3
        with self.assertRaisesRegex(ValueError,'differing pixels'):compare_frame(bad,frame,'fixture')

    def test_visual_diagnostics_group_palette_changes_with_exact_bounds(self):
        import json
        actual=[[5]*64 for _ in range(64)]
        expected=copy.deepcopy(actual)
        for y in (60,61):
            for x in range(3,9):expected[y][x]=11
        expected[40][20]=8
        with self.assertRaises(ValueError) as caught:compare_frame(actual,expected,'fixture')
        groups=json.loads(str(caught.exception).split('palette_groups=',1)[1].split('; omitted_palette_groups=',1)[0])
        self.assertEqual([(g['expected'],g['actual'],g['count'],g['bounds']) for g in groups],
                         [(11,5,12,[3,60,9,62]),(8,5,1,[20,40,21,41])])
        self.assertTrue(groups[0]['fills_bounds'])
        self.assertTrue(all(len(g['samples'])<=4 for g in groups))
        with self.assertRaises(ValueError) as limited:compare_frame(actual,expected,'region',(0,50,16,64))
        self.assertIn('12 differing pixels',str(limited.exception))
