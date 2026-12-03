#!/usr/bin/env python3
"""Calibrate Shenzhen ONNX models and verify Qualcomm QNN HTP inference."""

import argparse
import collections
import json
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort


def preprocess(image):
    height, width = image.shape[:2]
    scale = min(640 / width, 640 / height)
    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
    w, h = int(width * scale), int(height * scale)
    canvas[:h, :w] = cv2.resize(image, (w, h))
    return np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255


def extract(args):
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for video in sorted(Path(args.videos).glob('*.mp4')):
        capture = cv2.VideoCapture(str(video))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        for index, position in enumerate(np.linspace(0, max(0, count - 1), args.frames + 2, dtype=int)[1:-1]):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            success, image = capture.read()
            if success:
                name = f'{video.stem}_{index:03d}.jpg'
                if not cv2.imwrite(str(destination / name), image):
                    raise RuntimeError(f'Cannot write {name}')
                manifest.append({'image': name, 'video': str(video), 'frame': int(position)})
        capture.release()
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Extracted {len(manifest)} real frames', flush=True)


def quantize(args):
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize as quantize_model
    from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

    output = Path(args.output)
    if '0526' not in Path(args.model).name:
        raise ValueError('This raw-head decoder is verified only for shenzhen-0526.onnx')
    output.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(args.model)
    if any(t.data_type == onnx.TensorProto.FLOAT16 for t in model.graph.initializer) or any(
        i.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 for i in model.graph.input
    ):
        def convert_graph(graph):
            def convert_tensor(tensor):
                if tensor.data_type == onnx.TensorProto.FLOAT16:
                    tensor.CopyFrom(onnx.numpy_helper.from_array(
                        onnx.numpy_helper.to_array(tensor).astype(np.float32), tensor.name))

            for tensor in graph.initializer:
                convert_tensor(tensor)
            for value in list(graph.input) + list(graph.output) + list(graph.value_info):
                if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
                    value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
            for node in graph.node:
                for attribute in node.attribute:
                    if attribute.type == onnx.AttributeProto.TENSOR:
                        convert_tensor(attribute.t)
                    elif attribute.type == onnx.AttributeProto.GRAPH:
                        convert_graph(attribute.g)
                    elif node.op_type == 'Cast' and attribute.name == 'to' and attribute.i == 10:
                        attribute.i = onnx.TensorProto.FLOAT

        convert_graph(model.graph)
    # Do not quantize decoded coordinates and logits with a shared scale.
    # Keep all learned operators on HTP; decode the three raw heads on the host.
    heads = [node for node in model.graph.node if node.op_type == 'Conv'
             and '/model.24/m.' in node.name]
    if len(heads) != 3:
        raise ValueError('Expected three Shenzhen detection heads')
    raw = output.with_suffix('.raw.onnx')
    onnx.save(model, raw)
    onnx.utils.extract_model(str(raw), str(raw), [model.graph.input[0].name],
                             [node.output[0] for node in heads])
    model = onnx.load(raw)
    # HTP v68 rejects 5x5 pooling here. Two stride-one 3x3 max pools are exact.
    nodes = []
    for node in model.graph.node:
        if node.op_type == 'MaxPool':
            attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if attributes.get('kernel_shape') != [5, 5] or attributes.get('strides') != [1, 1]:
                raise ValueError('Unexpected pooling configuration')
            intermediate = node.output[0] + '_3x3'
            nodes.append(onnx.helper.make_node('MaxPool', [node.input[0]], [intermediate],
                         name=node.name + '_first', kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
            nodes.append(onnx.helper.make_node('MaxPool', [intermediate], list(node.output),
                         name=node.name + '_second', kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # ORT's MaxPool QDQ quantizer requires opset >= 12 (source is opset 11).
    model = onnx.version_converter.convert_version(model, 13)
    fp32 = output.with_suffix('.fp32.onnx')
    onnx.save(model, fp32)
    preprocessed = output.with_suffix('.preprocessed.onnx')
    changed = qnn_preprocess_model(str(fp32), str(preprocessed))
    source = str(preprocessed if changed else fp32)
    paths = sorted(Path(args.images).glob('*.jpg'))
    if len(paths) < 20:
        raise ValueError('At least 20 real calibration images required')

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.paths = iter(paths)

        def get_next(self):
            path = next(self.paths, None)
            if path is None:
                return None
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Cannot read {path}')
            return {'images': preprocess(image)}

        def rewind(self):
            self.paths = iter(paths)

    activation_type = QuantType.QUInt16 if args.activation_bits == 16 else QuantType.QUInt8
    config = get_qnn_qdq_config(source, Reader(), activation_type=activation_type,
                                weight_type=QuantType.QUInt8,
                                op_types_to_quantize=['Conv', 'Sigmoid', 'Mul', 'Add',
                                                      'Concat', 'MaxPool', 'Resize'])
    quantize_model(source, str(output), config)
    result = onnx.load(output)
    onnx.checker.check_model(result)
    report = {
        'source': str(Path(args.model).resolve()), 'calibration_images': len(paths),
        'quantization': f'QDQ W8A{args.activation_bits} (QNN unsigned integers)',
        'operators': dict(collections.Counter(node.op_type for node in result.graph.node)),
        'bytes': output.stat().st_size,
    }
    output.with_suffix('.quantization.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def run(args):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.enable_profiling = True
    if args.backend:
        if 'QNNExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError(f'QNN EP unavailable: {ort.get_available_providers()}')
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
        providers = [('QNNExecutionProvider', {'backend_path': args.backend,
                                              'htp_performance_mode': 'burst'})]
    else:
        providers = ['CPUExecutionProvider']
    start = time.perf_counter()
    session = ort.InferenceSession(args.model, sess_options=options, providers=providers)
    session.disable_fallback()
    initialization = time.perf_counter() - start
    image = cv2.imread(args.image)
    if image is None:
        raise ValueError(f'Cannot read {args.image}')
    data = preprocess(image)
    inputs = {session.get_inputs()[0].name: data}
    for _ in range(args.warmup):
        session.run(None, inputs)
    durations = []
    for _ in range(args.runs):
        start = time.perf_counter()
        outputs = session.run(None, inputs)
        durations.append((time.perf_counter() - start) * 1000)
    if len(outputs) == 3:
        anchors = (((10, 13), (16, 30), (33, 23)),
                   ((30, 61), (62, 45), (59, 119)),
                   ((116, 90), (156, 198), (373, 326)))
        decoded = []
        for head, anchor, stride in zip(outputs, anchors, (8, 16, 32), strict=True):
            _, _, h, w = head.shape
            values = head.reshape(1, 3, 22, h, w).transpose(0, 1, 3, 4, 2).copy()
            grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1) * stride
            values[..., :8] = (values[..., :8].reshape(1, 3, h, w, 4, 2)
                               * np.asarray(anchor, dtype=np.float32).reshape(1, 3, 1, 1, 1, 2)
                               + grid.reshape(1, 1, h, w, 1, 2)).reshape(1, 3, h, w, 8)
            decoded.append(values.reshape(1, -1, 22))
        output = np.concatenate(decoded, axis=1)
    else:
        output = outputs[0]
    if not np.isfinite(output).all():
        raise RuntimeError('Non-finite inference output')
    profile = session.end_profiling()
    events = json.loads(Path(profile).read_text())
    executed = collections.Counter(event.get('args', {}).get('provider') for event in events
                                   if event.get('args', {}).get('provider'))
    if args.backend and (not executed.get('QNNExecutionProvider') or executed.get('CPUExecutionProvider')):
        raise RuntimeError(f'Not exclusively NPU execution: {executed}')
    rows = output.reshape(-1, 22)
    confidence = 1 / (1 + np.exp(-np.clip(rows[:, 8], -80, 80)))
    selected = np.flatnonzero(confidence > 0.5)
    boxes, scores = [], []
    scale = min(640 / image.shape[1], 640 / image.shape[0])
    for index in selected:
        corners = rows[index, :8].reshape(4, 2) / scale
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        boxes.append([int(lo[0]), int(lo[1]), max(1, int(hi[0] - lo[0])), max(1, int(hi[1] - lo[1]))])
        scores.append(float(confidence[index]))
    kept = cv2.dnn.NMSBoxes(boxes, scores, 0.7, 0.3)
    detections = []
    for position in np.asarray(kept).reshape(-1):
        index = selected[int(position)]
        corners = rows[index, :8].reshape(4, 2) / scale
        detections.append({'confidence': float(confidence[index]), 'corners': corners.tolist(),
                           'color': int(rows[index, 9:13].argmax()),
                           'genre': int(rows[index, 13:22].argmax())})
        cv2.polylines(image, [corners.astype(np.int32)], True, (0, 255, 0), 2)
    prefix = Path(args.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(prefix) + '.npy', output)
    cv2.imwrite(str(prefix) + '.jpg', image)
    report = {
        'model': args.model, 'onnxruntime': ort.__version__, 'providers': session.get_providers(),
        'executed_providers': dict(executed), 'initialization_s': initialization,
        'runs': args.runs, 'mean_ms': float(np.mean(durations)),
        'p50_ms': float(np.median(durations)), 'p95_ms': float(np.percentile(durations, 95)),
        'inference_fps': 1000 / float(np.mean(durations)), 'output_shape': list(output.shape),
        'detections': detections, 'profile': profile,
    }
    Path(str(prefix) + '.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('extract')
    p.add_argument('--videos', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--frames', type=int, default=8)
    p.set_defaults(function=extract)
    p = commands.add_parser('quantize')
    p.add_argument('--model', required=True)
    p.add_argument('--images', required=True)
    p.add_argument('--activation-bits', type=int, choices=(8, 16), default=8)
    p.add_argument('--output', required=True)
    p.set_defaults(function=quantize)
    p = commands.add_parser('run')
    p.add_argument('--model', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--backend', help='Absolute libQnnHtp.so path; omit for CPU reference')
    p.add_argument('--runs', type=int, default=100)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--output', required=True)
    p.set_defaults(function=run)
    args = parser.parse_args()
    args.function(args)


if __name__ == '__main__':
    main()
