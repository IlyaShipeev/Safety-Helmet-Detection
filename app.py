"""Local Streamlit demo: streamlit run app.py."""
import io
import json
import time
from pathlib import Path
import streamlit as st
import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_tensor

"""Torchvision COCO transfer learning, with no external training framework."""
import torchvision
from torch import nn
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.ssd import SSDClassificationHead


def build_model(config, pretrained=True):
    name = config['model']
    factory = getattr(torchvision.models.detection, name)
    args = dict(weights='DEFAULT' if pretrained else None, weights_backbone=None)
    if name != 'ssd300_vgg16':
        args.update(min_size=config.get('image_size', 480), max_size=config.get('max_size', 640))
    model = factory(**args)
    if not pretrained and name != 'ssd300_vgg16':
        # Фабрика без COCO weights создаёт обычный BatchNorm вместо FrozenBN.
        # Восстанавливаем именно COCO-архитектуру без повторного скачивания весов.
        def freeze_norm(module):
            for key, child in list(module.named_children()):
                if isinstance(child, nn.BatchNorm2d):
                    eps = 0.0 if name == 'fasterrcnn_resnet50_fpn' else 1e-5
                    setattr(module, key, FrozenBatchNorm2d(child.num_features, eps=eps))
                else:
                    freeze_norm(child)
        freeze_norm(model)
    if name == 'ssd300_vgg16':
        channels = [layer.in_channels for layer in model.head.classification_head.module_list]
        model.head.classification_head = SSDClassificationHead(channels, model.anchor_generator.num_anchors_per_location(), 3)
        model.score_thresh = .001
    else:
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features, 3)
        model.roi_heads.score_thresh = .001
    strategy = config.get('strategy', 'partial')
    if strategy == 'heads':
        for p in model.backbone.parameters():
            p.requires_grad = False
    elif strategy == 'full':
        for p in model.parameters():
            p.requires_grad = True
    return model

def draw_predictions(image, pred, threshold=.5):
    image=image.copy(); draw=ImageDraw.Draw(image)
    for box,label,score in zip(pred['boxes'],pred['labels'],pred['scores']):
        if score<threshold: continue
        color='lime' if int(label)==1 else 'red'
        draw.rectangle(box.tolist(),outline=color,width=2)
        draw.text((float(box[0]),float(box[1])),f"{('background','helmet','head')[int(label)]} {float(score):.2f}",fill=color)
    return image



st.title('Construction Safety Detection')
st.caption('Демонстрационный ML-проект, не система автономного принятия критических решений по безопасности.')
paths=sorted(p for p in Path('experiments').glob('*/best.pt') if p.parent.name not in ('smoke','overfit'))
selection=Path('reports/selected_model.json')
if selection.exists():
    winner=json.loads(selection.read_text())['experiment']
    paths.sort(key=lambda p:p.parent.name!=winner)
if not paths:
    st.info('Сначала обучите модель: локальные checkpoints пока отсутствуют.'); st.stop()
checkpoint=st.selectbox('Модель',paths)
threshold_path=checkpoint.parent/'threshold.json'
default_threshold=json.loads(threshold_path.read_text())['threshold'] if threshold_path.exists() else .5
threshold=st.slider('Confidence threshold',0.,1.,float(default_threshold),.01,key=str(checkpoint))

@st.cache_resource
def load_model(path):
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    model=build_model(ckpt['config'],pretrained=False); model.load_state_dict(ckpt['model']); model.eval()
    return model

upload=st.file_uploader('Изображение',type=['jpg','jpeg','png'])
if upload:
    image=Image.open(upload).convert('RGB'); model=load_model(str(checkpoint))
    start=time.perf_counter()
    with torch.inference_mode(): pred=model([to_tensor(image)])[0]
    elapsed=time.perf_counter()-start
    keep=pred['scores']>=threshold
    helmets=int(((pred['labels']==1)&keep).sum()); heads=int(((pred['labels']==2)&keep).sum())
    st.write(f'Каски: {helmets}; головы без касок: {heads}; inference: {elapsed*1000:.1f} ms (CPU)')
    st.caption('Количество касок не равно количеству работников: модель обнаруживает объекты, а не идентифицирует людей.')
    if heads: st.warning('Обнаружены головы без касок — потенциальное нарушение.')
    result=draw_predictions(image,pred,threshold); st.image(result)
    buffer=io.BytesIO(); result.save(buffer,format='PNG')
    st.download_button('Сохранить результат',buffer.getvalue(),'prediction.png','image/png')
