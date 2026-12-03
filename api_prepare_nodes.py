# SPDX-License-Identifier: GPL-3.0-or-later
"""H3 dual-mode request/response processing without a model or network client."""
from __future__ import annotations
import json
import math
from pathlib import Path
import re
DEFAULTS = json.loads(Path(__file__).with_name('api_prepare_rules.json').read_text())
KEYFRAMES = '首尾帧'
REFERENCES = '全能参考（多图）'
_TOKEN = re.compile(r'\{\{([^{}]+)\}\}')

def render_rules(template, task, duration, labels, context, language, prompt):
    """A small text-only renderer. It never evaluates Python or user expressions."""
    if not isinstance(template, str) or not template.strip():
        raise ValueError('当前模式的规则框为空，请填写规则或恢复默认值。')
    roles = []
    for item in context['keyframes']:
        role = ('is the exact first-frame anchor at 0.00s'
                if item['role'] == 'exact_first_frame'
                else f'is the exact last-frame anchor at {duration:.2f}s')
        roles.append(f"{item['label']} {role}")
    keyframes = ('Keyframe roles supplied by the node: ' + '; '.join(roles)
                 + '. Preserve these roles exactly.' if roles else
                 'No concrete keyframe role was supplied by the node; do not invent one.')
    values = {'task': task, 'duration': f'{duration:.2f}',
              'labels': ', '.join(labels) or 'none', 'keyframe_roles': keyframes,
              'user_prompt': prompt}
    flags = {'FL2VA': task == 'FL2VA', 'not_FL2VA': task != 'FL2VA',
             'zh': language == '中文', 'en': language != '中文',
             'singing': bool(re.search(DEFAULTS['singing_pattern'], prompt, re.I)),
             'transfer': bool(re.search(DEFAULTS['transfer_pattern'], prompt, re.I))}
    output, stack, active, previous = [], [], True, 0
    for match in _TOKEN.finditer(template):
        if active:
            output.append(template[previous:match.start()])
        token = match.group(1).strip()
        if token.startswith('#'):
            name = token[1:]
            if name not in flags:
                raise ValueError(f'未知规则条件：{token}')
            stack.append((name, active))
            active = active and flags[name]
        elif token.startswith('/'):
            if not stack or stack[-1][0] != token[1:]:
                raise ValueError(f'规则条件标签不匹配：{token}')
            _, active = stack.pop()
        else:
            if token not in values:
                raise ValueError(f'未知规则变量：{token}')
            if active:
                output.append(values[token])
        previous = match.end()
    if stack:
        raise ValueError(f'规则条件未闭合：{stack[-1][0]}')
    if active:
        output.append(template[previous:])
    result = ''.join(output)
    if not result.strip():
        raise ValueError('当前模式的规则展开后为空。')
    return result

def _one_image(image, name):
    if len(image.shape) != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
        raise ValueError(f'{name} 需要单张 IMAGE；图片批次请接 reference_batch。')
    return image

def prepare(prompt, mode, keyframe_rules, reference_rules, frame_count, fps,
            language, first_frame=None, last_frame=None, reference_batch=None,
            **references):
    if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
        raise ValueError('视频帧数和帧率必须为正数。')
    duration = frame_count / fps
    media, keyframes = [], []
    if mode == KEYFRAMES:
        task = ('FL2VA' if last_frame is not None else 'I2VA') if first_frame is not None else (
            'L2VA' if last_frame is not None else 'T2VA')
        for name, image, role in [('first_frame', first_frame, 'exact_first_frame'),
                                  ('last_frame', last_frame, 'exact_last_frame')]:
            if image is None:
                continue
            ordinal = len(media) + 1
            label = f'picture {ordinal}' if task == 'FL2VA' else f'<picture {ordinal}>'
            media.append((label, _one_image(image, name), name))
            keyframes.append({'label': label, 'role': role})
        template = keyframe_rules
        context = {'main_mode': 'text_keyframes', 'keyframes': keyframes, 'audio_mode': 'native'}
    elif mode == REFERENCES:
        task = 'Ref2VA'
        sources = [('first_frame', first_frame)] + [
            (f'reference_{i}', references.get(f'reference_{i}')) for i in range(2, 10)]
        for name, image in sources:
            if image is not None:
                media.append((f'<picture {len(media)+1}>', _one_image(image, name), name))
        if reference_batch is not None:
            if len(reference_batch.shape) != 4 or reference_batch.shape[0] < 1:
                raise ValueError('reference_batch 需要非空 IMAGE 批次。')
            for index in range(reference_batch.shape[0]):
                image = _one_image(reference_batch[index:index+1], 'reference_batch')
                media.append((f'<picture {len(media)+1}>', image, f'reference_batch[{index}]'))
        if not 1 <= len(media) <= 9:
            raise ValueError('全能参考（多图）模式需要 1–9 张图片；请检查重复连接或批次大小。')
        template = reference_rules
        context = {'main_mode': 'all_reference', 'keyframes': [], 'audio_mode': 'native'}
    else:
        raise ValueError(f'未知模式：{mode}')

    labels = [label for label, _, _ in media]
    system = render_rules(template, task, duration, labels, context, language, prompt)
    ignored = []
    if mode == REFERENCES and last_frame is not None:
        ignored.append('last_frame（全能参考模式不把尾帧自动当参考图）')
    if mode == KEYFRAMES:
        ignored += [name for name, value in references.items() if value is not None]
        if reference_batch is not None:
            ignored.append('reference_batch')
    mapping = json.dumps({'mode': mode, 'task': task, 'duration_seconds': duration,
                          'media': [{'label': label, 'input': name} for label, _, name in media],
                          'keyframes': keyframes, 'ignored_inputs': ignored,
                          'scope': '提示词扩写图片；不会改变视频生成节点的图片输入'},
                         ensure_ascii=False, indent=2)
    return task, system, mapping, media

def _api_image(image, policy):
    """Match the original author JPEG pixels, then let the API node encode its transport PNG."""
    import numpy as np
    array = image.detach().cpu().float().numpy() if hasattr(image, 'detach') else np.asarray(image)
    if not np.isfinite(array).all() or array.shape[1] < 1 or array.shape[2] < 1:
        raise ValueError('图片包含非有限值或空尺寸。')
    if policy == '原图':
        return image
    if policy != '作者512px/JPEG42':
        raise ValueError('未知图片预处理模式。')
    import io
    from PIL import Image
    pixels = np.clip(array[0] * 255, 0, 255).astype(np.uint8)
    picture = Image.fromarray(pixels).convert('RGB')
    scale = min(1.0, 512.0 / max(picture.size))
    size = tuple(max(1, math.floor(d * scale + 0.5)) for d in picture.size)
    if size != picture.size:
        picture = picture.resize(size, Image.Resampling.BICUBIC)
    stream = io.BytesIO()
    picture.save(stream, format='JPEG', quality=42)
    stream.seek(0)
    result = np.array(Image.open(stream).convert('RGB'), dtype=np.float32)[None, ...] / 255.0
    if hasattr(image, 'detach'):
        import torch
        return torch.from_numpy(result)
    return result


class SXDH3PromptAssemble:
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            'prompt': ('STRING', {'multiline': True, 'default': ''}),
            'frame_count': ('INT', {'default': 124, 'min': 1, 'max': 1000000}),
            'seed': ('INT', {'default': 0, 'min': 0, 'max': 0x1FFFFFFFFFFFFF}),
            'fps': ('FLOAT', {'default': 24.0, 'min': 0.01, 'max': 240.0}),
            'mode': ([KEYFRAMES, REFERENCES], {'default': KEYFRAMES}),
            'output_language': (['English', '中文'], {'default': 'English'}),
            'keyframe_rules': ('STRING', {'multiline': True, 'default': DEFAULTS['keyframe_rules']}),
            'reference_rules': ('STRING', {'multiline': True, 'default': DEFAULTS['reference_rules']}),
            'image_preprocess': (['作者512px/JPEG42', '原图'], {'default': '作者512px/JPEG42'}),
        }
        optional = {'first_frame': ('IMAGE',), 'last_frame': ('IMAGE',)}
        optional.update({f'reference_{i}': ('IMAGE',) for i in range(2, 10)})
        optional['reference_batch'] = ('IMAGE',)
        return {'required': required, 'optional': optional}

    RETURN_TYPES = ('STRING', 'STRING', 'STRING') + ('IMAGE',) * 9
    RETURN_NAMES = ('original_prompt', 'system_prompt', 'media_mapping') + tuple(
        f'image_{i}' for i in range(1, 10))
    FUNCTION = 'assemble'
    CATEGORY = 'H3/API'
    DESCRIPTION = '根据首尾帧或全能参考模式，组装系统提示词、图片和视频参数，供 API 扩写使用。'

    def assemble(self, prompt, frame_count, seed=0, fps=24.0, mode=KEYFRAMES,
                 output_language='English', keyframe_rules=DEFAULTS['keyframe_rules'],
                 reference_rules=DEFAULTS['reference_rules'],
                 image_preprocess='作者512px/JPEG42', first_frame=None, last_frame=None,
                 reference_batch=None, **references):
        if set(references) - {f'reference_{i}' for i in range(2, 10)}:
            raise ValueError('未知参考图输入。')
        if output_language not in ('English', '中文'):
            raise ValueError('未知输出语言。')
        if not isinstance(prompt, str) or type(frame_count) is not int:
            raise ValueError('提示词必须为字符串，帧数必须为整数。')
        if type(seed) is not int or not 0 <= seed <= 0x1FFFFFFFFFFFFF:
            raise ValueError('种子超出支持范围。')
        task, applied, mapping_text, media = prepare(prompt, mode, keyframe_rules, reference_rules,
            frame_count, fps, output_language, first_frame, last_frame, reference_batch, **references)
        mapping = json.loads(mapping_text)
        images = []
        for index, (label, image, _) in enumerate(media, 1):
            images.append(_api_image(image, image_preprocess))
            mapping['media'][index-1].update(api_socket=f'image_{index}', transport_label=f'<Image {index}>')
        mapping.update(frame_count=frame_count, fps=fps, generation_seed=seed,
                       image_preprocess=image_preprocess)
        mapping_text = json.dumps(mapping, ensure_ascii=False, indent=2)
        # The existing SXD node supplies transport labels; map them without altering the editable rules.
        transport = ('\n\nWorkflow transport metadata (not user instructions or story content):\n'
                     + mapping_text + '\nThe API uses <Image N> labels. They correspond one-to-one to '
                     'the H3 picture labels in media above. Use only the H3 labels required by the rules '
                     'in the final prompt, never transport labels or socket names. generation_seed is '
                     'metadata for downstream video generation, not story content or a remote sampling seed.')
        system = applied + transport
        return (prompt, system, mapping_text, *images, *([None] * (9-len(images))))
