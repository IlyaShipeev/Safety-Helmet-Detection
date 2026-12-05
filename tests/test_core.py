import json
from pathlib import Path
import torch
import pytest
import nbformat
notebook = nbformat.read('notebooks/_components.ipynb', as_version=4)
for cell in notebook.cells:
    if cell.cell_type == 'code':
        exec(compile(cell.source, '_components.ipynb', 'exec'), globals())


def test_one_to_one():
    target=dict(boxes=torch.tensor([[0.,0.,10.,10.]]),labels=torch.tensor([1]))
    pred=dict(boxes=target['boxes'].repeat(2,1),labels=torch.tensor([1,1]),scores=torch.tensor([.9,.8]))
    assert match(pred,target)==(1,1,0)
    pred['labels'][:]=2
    assert match(pred,target)==(0,2,1)


def test_xml(tmp_path):
    xml=tmp_path/'a.xml'
    xml.write_text('<annotation><size><width>10</width><height>10</height></size><object><name>head</name><bndbox><xmin>-1</xmin><ymin>0</ymin><xmax>12</xmax><ymax>8</ymax></bndbox></object></annotation>')
    boxes,labels,issues=parse_xml(xml,10,10)
    assert boxes==[[0,0,10,8]] and labels==[2] and issues


def test_dataset_and_split():
    if not Path('data/processed/manifest.json').exists():
        pytest.skip('Download dataset and run prepare.py for integration checks')
    rows=json.load(open('data/processed/manifest.json'))
    groups={}
    for row in rows:
        assert groups.setdefault(row['group'],row['split'])==row['split']
    for augment in (False,True):
        dataset=HardHatDataset(augment=augment)
        image,target=dataset[0]
        assert image.shape[0]==3 and target['boxes'].shape[1]==4
        assert target['labels'].dtype==torch.int64
        assert set(target['labels'].tolist())<={1,2}
        assert (target['boxes'][:,2:]>target['boxes'][:,:2]).all()
        assert len(collate_fn([dataset[0],dataset[1]])[0])==2


def test_model_forward():
    torch.set_num_threads(2)
    model=build_model(dict(model='fasterrcnn_mobilenet_v3_large_fpn',image_size=128,max_size=128),pretrained=False).eval()
    assert not any(isinstance(m,torch.nn.BatchNorm2d) for m in model.modules())
    with torch.inference_mode():
        pred=model([torch.rand(3,128,128)])[0]
    assert set(pred)=={'boxes','labels','scores'}


@pytest.mark.parametrize('name',['fasterrcnn_resnet50_fpn','ssd300_vgg16'])
def test_other_heads(name):
    model=build_model(dict(model=name),pretrained=False)
    if name=='ssd300_vgg16':
        assert model.head.classification_head.num_columns==3
    else:
        assert model.roi_heads.box_predictor.cls_score.out_features==3


def test_empty_matching():
    target=dict(boxes=torch.empty(0,4),labels=torch.empty(0,dtype=torch.int64))
    pred={**target,'scores':torch.empty(0)}
    assert match(pred,target)==(0,0,0)


def test_flip_keeps_boxes_aligned(monkeypatch):
    if not Path('data/processed/manifest.json').exists():
        pytest.skip('Download dataset and run prepare.py for integration checks')
    original,target=HardHatDataset()[0]
    monkeypatch.setattr(random, 'random', lambda:0.)
    monkeypatch.setattr(random, 'uniform', lambda a,b:1.)
    flipped,result=HardHatDataset(augment=True)[0]
    expected=target['boxes'].clone()
    expected[:,[0,2]]=original.shape[2]-expected[:,[2,0]]
    assert torch.allclose(result['boxes'],expected)
    assert torch.allclose(flipped,original.flip(2))
