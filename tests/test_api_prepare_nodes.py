import ast
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import types
import unittest
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('api_prepare_under_test', ROOT/'api_prepare_nodes.py')
nodes = importlib.util.module_from_spec(spec);spec.loader.exec_module(nodes)
bridge = types.SimpleNamespace(SXDH3PromptAssemble=nodes.SXDH3PromptAssemble)
oracle = types.SimpleNamespace(re=__import__('re'),json=json,math=__import__('math'),io=io,base64=base64,
    DEFAULTS=nodes.DEFAULTS,KEYFRAMES=nodes.KEYFRAMES,REFERENCES=nodes.REFERENCES,_TOKEN=nodes._TOKEN)
namespace=vars(oracle)
for file,names in [('nodes.py',{'render_rules','_one_image','prepare'}),('runtime.py',{'_image_data'})]:
    source=(ROOT/file).read_text()
    functions=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=functions,type_ignores=[]),file,'exec'),namespace)
oracle.runtime=types.SimpleNamespace(_image_data=oracle._image_data)

class Tensor:
    def __init__(self, array):self.array = np.asarray(array, dtype=np.float32)
    @property
    def shape(self):return self.array.shape
    def __getitem__(self, key):return Tensor(self.array[key])
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return self.array

def img(n=1, value=0.4):return np.full((n,20,40,3), value, np.float32)

class BridgeTests(unittest.TestCase):
    def assemble(self, **kwargs):
        args = dict(prompt='走向门口', frame_count=124, seed=123, fps=24,
                    mode=nodes.KEYFRAMES, output_language='English',
                    keyframe_rules=nodes.DEFAULTS['keyframe_rules'], reference_rules=nodes.DEFAULTS['reference_rules'])
        args.update(kwargs)
        return bridge.SXDH3PromptAssemble().assemble(**args)

    def test_120_original_rule_parity_cases(self):
        count = 0
        for lang in ['English','中文']:
            for prompt in ['走向门口','唱歌','变成金色','唱歌并替换人物']:
                for frames in [81,124,240]:
                    for mode,first,last in [(nodes.KEYFRAMES,None,None),(nodes.KEYFRAMES,img(),None),
                                             (nodes.KEYFRAMES,None,img()),(nodes.KEYFRAMES,img(),img()),
                                             (nodes.REFERENCES,img(),None)]:
                        r=self.assemble(prompt=prompt,frame_count=frames,mode=mode,output_language=lang,first_frame=first,last_frame=last)
                        task,msg,mapping=oracle.prepare(prompt,mode,nodes.DEFAULTS['keyframe_rules'],nodes.DEFAULTS['reference_rules'],
                            frames,24,lang,Tensor(first) if first is not None else None,Tensor(last) if last is not None else None)
                        self.assertEqual(json.loads(r[2])['task'],task);self.assertTrue(r[1].startswith(msg[0]['content']+'\n\n'))
                        before=json.loads(mapping);after=json.loads(r[2]);self.assertEqual(before['keyframes'],after['keyframes'])
                        self.assertEqual([(m['label'],m['input']) for m in before['media']],[(m['label'],m['input']) for m in after['media']])
                        self.assertEqual(r[0],prompt);count+=1
        self.assertEqual(count,120)

    def test_image_preprocess_matches_original_decoded_pixels(self):
        random=np.random.default_rng(7).random((1,720,1001,4),dtype=np.float32)
        r=self.assemble(first_frame=random)
        data=oracle._image_data(Tensor(random));expected=np.array(Image.open(io.BytesIO(base64.b64decode(data.split(',')[1]))).convert('RGB'))
        np.testing.assert_array_equal(np.rint(r[3][0]*255).astype(np.uint8),expected)
        self.assertEqual(max(r[3].shape[1:3]),512)
        r=self.assemble(first_frame=random,image_preprocess='原图');self.assertIs(r[3],random)

    def test_sparse_refs_batch_order_and_ignored_tail(self):
        r=self.assemble(mode=nodes.REFERENCES,first_frame=img(value=0),last_frame=img(value=.8),reference_4=img(value=1),reference_batch=img(2,.5))
        m=json.loads(r[2]);self.assertEqual([x['input'] for x in m['media']],['first_frame','reference_4','reference_batch[0]','reference_batch[1]'])
        self.assertEqual([x['api_socket'] for x in m['media']],[f'image_{i}' for i in range(1,5)])
        self.assertEqual(m['keyframes'],[]);self.assertEqual(len(m['ignored_inputs']),1)
        self.assertLess(r[3].mean(),.02);self.assertGreater(r[4].mean(),.98)
        self.assertTrue(all(v is None for v in r[7:]))

    def test_ref_limits_and_invalid_inputs(self):
        self.assertEqual(len(json.loads(self.assemble(mode=nodes.REFERENCES,reference_batch=img(9))[2])['media']),9)
        for params in [dict(mode=nodes.REFERENCES),dict(mode=nodes.REFERENCES,reference_batch=img(10)),
                       dict(first_frame=img(2)),dict(fps=0),dict(frame_count=0),dict(fps=float('nan')),
                       dict(mode='unknown'),dict(reference_99=img()),dict(first_frame=np.full((1,1,1,3),np.nan))]:
            with self.subTest(params=list(params)),self.assertRaises(ValueError):self.assemble(**params)

    def test_inactive_rules_and_images_are_ignored(self):
        r=self.assemble(keyframe_rules='BASE {{task}}',reference_rules='{{invalid}}',first_frame=img(),reference_4=img())
        self.assertEqual(r[1].split('\n\nWorkflow transport metadata')[0],'BASE I2VA');self.assertEqual(len(json.loads(r[2])['media']),1)
        r=self.assemble(mode=nodes.REFERENCES,keyframe_rules='{{invalid}}',reference_rules='REF {{task}}',reference_4=img())
        self.assertEqual(r[1].split('\n\nWorkflow transport metadata')[0],'REF Ref2VA')

    def test_renderer_validation_and_literal_user_input(self):
        for bad in ['', '{{bad}}','{{#singing}}unclosed','{{/zh}}','{{#bad}}x{{/bad}}']:
            with self.subTest(bad=bad),self.assertRaises(ValueError):self.assemble(keyframe_rules=bad)
        r=self.assemble(keyframe_rules='{{user_prompt}}',prompt='{{#zh}}literal {{task}}{{/zh}}')
        self.assertEqual(r[1].split('\n\nWorkflow transport metadata')[0],'{{#zh}}literal {{task}}{{/zh}}')
        self.assertEqual(self.assemble(keyframe_rules='{{#zh}}A{{#singing}}B{{/singing}}{{/zh}}',output_language='中文',prompt='唱歌')[1].split('\n\nWorkflow transport metadata')[0],'AB')









    def test_existing_api_response_is_unmodified(self):
        spec=importlib.util.spec_from_file_location('api_snapshot',ROOT/'api_text_nodes.py')
        api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
        raw='S1 says hello. photo.png\nintegrated_multimodal_description: unchanged <think>literal</think>'
        def fake(req,timeout):
            return io.BytesIO(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':raw}}]}).encode())
        api._open=fake
        r=self.assemble(first_frame=img())
        text,status=api.SXDOpenAITextFallback().run(r[0],r[1],'https://example.invalid/v1','','vision-model',image_1=r[3])
        self.assertEqual(status,'success');self.assertEqual(text,raw)

if __name__=='__main__':unittest.main(verbosity=2)
