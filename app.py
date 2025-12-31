# -*- coding: utf-8 -*-
# ============================================================
# 🔥 ROCK DETECTOR FLASK GUI - الكود الكامل الجاهز
# - رفع صور مضمون 100%
# - مربعات ملونة حول الصخور
# - واجهة جميلة Glassmorphism
# ============================================================

import os, json, random, gc
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet50, ResNet50_Weights
import matplotlib.pyplot as plt
import base64
import io
import time
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

# ------------------------- CBAM Attention Module -------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(concat)
        return x * self.sigmoid(out)

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

# ------------------------- Config ------------------------- 
IMG_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ANCHORS = [(0.08,0.10), (0.16,0.20), (0.30,0.36)]
CONF_THR = 0.45
NMS_IOU = 0.35
TOPK = 500

print(f"🚀 Using device: {DEVICE}")

# ------------------------- Model ------------------------- 
class AnchorGridDetector(nn.Module):
    def __init__(self, num_classes, anchors):
        super().__init__()
        self.num_classes = num_classes
        self.anchors = anchors
        self.na = len(anchors)

        b = resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V2,
            replace_stride_with_dilation=[False, False, True]
        )

        self.stem = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool)
        self.layer1 = b.layer1
        self.layer2 = b.layer2
        self.layer3 = b.layer3
        self.layer4 = b.layer4

        self.neck = nn.Sequential(
            nn.Conv2d(2048, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.cbam = CBAM(channels=256)
        pred_ch = self.na * (5 + num_classes)
        self.head = nn.Conv2d(256, pred_ch, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.neck(x)
        x = self.cbam(x)
        return self.head(x)

# ------------------------- Utils ------------------------- 
def box_iou_xyxy(a, b):
    N, M = a.size(0), b.size(0)
    if N == 0 or M == 0: return torch.zeros((N, M), device=a.device)
    x1 = torch.max(a[:, None, 0], b[None, :, 0])
    y1 = torch.max(a[:, None, 1], b[None, :, 1])
    x2 = torch.min(a[:, None, 2], b[None, :, 2])
    y2 = torch.min(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / (union + 1e-9)

def nms_xyxy(boxes, scores, iou_thr=0.5):
    if boxes.numel() == 0: return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1: break
        rest = order[1:]
        ious = box_iou_xyxy(boxes[i].unsqueeze(0), boxes[rest]).squeeze(0)
        order = rest[ious <= iou_thr]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)

def build_grid_anchors(H, W, anchors, device):
    ys = (torch.arange(H, device=device) + 0.5) / H
    xs = (torch.arange(W, device=device) + 0.5) / W
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    anchor_wh = torch.tensor(anchors, dtype=torch.float32, device=device)
    A_ = anchor_wh.size(0)
    cx = xx[:, :, None].expand(H, W, A_)
    cy = yy[:, :, None].expand(H, W, A_)
    w  = anchor_wh[None, None, :, 0].expand(H, W, A_)
    h  = anchor_wh[None, None, :, 1].expand(H, W, A_)
    return torch.stack([cx, cy, w, h], dim=-1)

def decode_pred(raw, grid_anchors_xywh):
    device = raw.device
    B, _, H, W = raw.shape
    A = grid_anchors_xywh.size(2)
    raw = raw.permute(0,2,3,1).contiguous().view(B, H, W, A, -1)
    tx,ty,tw,th = raw[...,0],raw[...,1],raw[...,2],raw[...,3]
    tobj = raw[...,4]
    cls_logits = raw[...,5:]
    anc = grid_anchors_xywh[None, ...]
    aw, ah = anc[...,2], anc[...,3]
    xs = (torch.arange(W, device=device).float())[None, None, :, None]
    ys = (torch.arange(H, device=device).float())[None, :, None, None]
    px = xs/W + torch.sigmoid(tx) / W
    py = ys/H + torch.sigmoid(ty) / H
    pw = aw * torch.exp(tw).clamp(max=10.0)
    ph = ah * torch.exp(th).clamp(max=10.0)
    return torch.sigmoid(tobj), torch.stack([px,py,pw,ph], dim=-1), cls_logits

# ------------------------- 🔥 PREDICT + DRAW BOXES ------------------------- 
@torch.no_grad()
def predict_image(model, img0, grid_anchors_xywh, class_names):
    model.eval()
    w0, h0 = img0.size
    img = img0.resize((IMG_SIZE, IMG_SIZE))
    img_t = T.ToTensor()(img).unsqueeze(0).to(DEVICE)

    raw = model(img_t)
    pred_obj, pred_xywh, cls_logits = decode_pred(raw, grid_anchors_xywh)

    detections = []
    pred_obj = pred_obj[0]
    pred_xywh = pred_xywh[0]
    cls_logits = cls_logits[0]
    
    for i in range(pred_obj.shape[0]):
        for j in range(pred_obj.shape[1]):
            for a in range(pred_obj.shape[2]):
                obj = pred_obj[i,j,a].item()
                if obj > CONF_THR:
                    cls_scores = torch.softmax(cls_logits[i,j,a], dim=0)
                    cls_id = cls_scores.argmax().item()
                    cls_conf = cls_scores[cls_id].item()
                    conf = obj * cls_conf
                    if conf > CONF_THR:
                        x, y, w, h = pred_xywh[i,j,a]
                        x1 = max(0, (x - w/2) * w0)
                        y1 = max(0, (y - h/2) * h0)
                        x2 = min(w0, (x + w/2) * w0)
                        y2 = min(h0, (y + h/2) * h0)
                        detections.append({
                            'box': [float(x1), float(y1), float(x2), float(y2)],
                            'conf': float(conf),
                            'cls': int(cls_id),
                            'cls_name': class_names[cls_id]
                        })

    # NMS
    if detections:
        boxes = torch.tensor([d['box'] for d in detections], device=DEVICE)
        scores = torch.tensor([d['conf'] for d in detections], device=DEVICE)
        keep = nms_xyxy(boxes, scores, NMS_IOU)
        detections = [detections[i] for i in keep.cpu().numpy()]

    # 🔥 DRAW BOXES
    vis = img0.copy()
    draw = ImageDraw.Draw(vis)
    colors = [(255,0,0), (0,255,0), (0,0,255), (255,255,0), (255,0,255), (0,255,255)]
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det['box'])
        color = colors[det['cls'] % len(colors)]
        
        # Thick box + white outline
        draw.rectangle([x1, y1, x2, y2], outline=color, width=5)
        draw.rectangle([x1-2, y1-2, x2+2, y2+2], outline=(255,255,255), width=3)
        
        # Label
        label = f"{det['cls_name']} {det['conf']:.2f}"
        bbox = draw.textbbox((0,0), label)
        lw, lh = bbox[2]-bbox[0], bbox[3]-bbox[1]
        draw.rectangle([x1, y1-lh-15, x1+lw+10, y1], fill=color)
        draw.text((x1+5, y1-lh-10), label, fill=(255,255,255))

    return vis, detections

# ------------------------- 🔥 LOAD MODEL ------------------------- 
def load_model_fixed(checkpoint_path):
    print(f"🔄 Loading {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    
    num_classes = checkpoint['num_classes']
    anchors = checkpoint['anchors']
    class_names = checkpoint['class_names']
    H, W = checkpoint['H'], checkpoint['W']

    model = AnchorGridDetector(num_classes, anchors).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    
    grid_anchors = build_grid_anchors(H, W, anchors, DEVICE)
    print(f"✅ Model loaded! {num_classes} classes, grid {H}x{W}")
    return model, grid_anchors, class_names

# ------------------------- 🔥 FLASK APP ------------------------- 
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20MB
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model
model_path = 'best_detector_rock_resnet50_cbam.pth'
loaded_model, loaded_grid_anchors, loaded_class_names = load_model_fixed(model_path)

@app.route('/')
def index():
    return '''
<!DOCTYPE html>
<html>
<head>
    <title>🪨 Rock Detector</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        .glass { backdrop-filter: blur(20px); background: rgba(255,255,255,0.1); }
        #result-img { max-height: 70vh; object-fit: contain; }
        #upload-area.dragover { border-color: #10b981 !important; background: rgba(16,185,129,0.2) !important; }
    </style>
</head>
<body class="bg-gradient-to-br from-indigo-600 via-purple-600 to-pink-600 min-h-screen p-8 text-white">
    <div class="max-w-6xl mx-auto">
        <div class="text-center mb-12">
            <h1 class="text-6xl font-black mb-4 drop-shadow-2xl">🪨 Rock Detector</h1>
            <p class="text-2xl opacity-90">ResNet50 + CBAM • Real-time Detection</p>
        </div>
        
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-8">
            <!-- Upload -->
            <div class="glass rounded-3xl p-12 border border-white/20 hover:border-white/40">
                <div class="text-center mb-8">
                    <i class="fas fa-image text-7xl text-cyan-300 mb-6"></i>
                    <h2 class="text-4xl font-bold mb-2">Upload Image</h2>
                    <p class="opacity-90 text-lg">Drop or click to detect rocks</p>
                </div>
                
                <form id="uploadForm" enctype="multipart/form-data" class="space-y-6">
                    <div id="upload-area" class="border-4 border-dashed border-white/30 rounded-3xl p-20 text-center hover:border-cyan-300 hover:bg-white/10 transition-all cursor-pointer group relative overflow-hidden">
                        <input type="file" id="imageInput" name="image" accept="image/*" class="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-10">
                        <i class="fas fa-cloud-upload-alt text-6xl text-gray-300 mb-8 group-hover:text-cyan-300 transition-all duration-300"></i>
                        <p class="text-3xl font-bold mb-4 group-hover:text-white transition-all">Drop image here or click</p>
                        <p class="opacity-75 text-xl">PNG, JPG, JPEG (max 20MB)</p>
                        <div id="file-name" class="mt-6 p-4 bg-white/20 rounded-2xl opacity-0 font-mono text-lg"></div>
                    </div>
                    
                    <button type="submit" id="predictBtn" disabled class="w-full bg-gradient-to-r from-emerald-500 to-teal-600 hover:from-emerald-600 hover:to-teal-700 text-white font-black py-8 px-12 rounded-3xl text-2xl shadow-2xl hover:shadow-3xl hover:scale-105 transition-all duration-300 disabled:opacity-50 disabled:cursor-not-allowed">
                        <i class="fas fa-magic mr-4"></i><span id="btnText">🔍 Detect Rocks</span>
                    </button>
                </form>
                
                <div id="debug" class="mt-6 p-4 bg-blue-500/20 border border-blue-500/50 rounded-2xl text-lg hidden"></div>
            </div>

            <!-- Results -->
            <div id="results" class="glass rounded-3xl p-12 border border-white/20 hidden">
                <div class="flex flex-col sm:flex-row justify-between items-start sm:items-center mb-12 gap-6">
                    <h2 class="text-4xl font-black flex-1">
                        <i class="fas fa-chart-line text-emerald-400 mr-6"></i>
                        Detection Results
                    </h2>
                    <div class="flex items-center space-x-4">
                        <span id="count" class="bg-emerald-500/30 text-emerald-200 px-8 py-4 rounded-3xl font-mono text-2xl border-4 border-emerald-500/50">0 objects</span>
                        <button onclick="downloadResult()" class="bg-gradient-to-r from-blue-500 to-indigo-600 hover:from-blue-600 hover:to-indigo-700 text-white px-8 py-4 rounded-3xl font-bold text-xl shadow-2xl hover:shadow-3xl transition-all">
                            <i class="fas fa-download mr-2"></i>Download PNG
                        </button>
                    </div>
                </div>
                
                <div class="mb-12">
                    <img id="result-img" class="w-full rounded-3xl shadow-2xl border-8 border-white/30" alt="Detection Results">
                </div>
                
                <div id="detections" class="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6"></div>
            </div>
        </div>
    </div>

    <script>
    let currentResult = null;
    
    // Drag & Drop + File handling
    const uploadArea = document.getElementById('upload-area');
    const imageInput = document.getElementById('imageInput');
    const fileNameDiv = document.getElementById('file-name');
    const predictBtn = document.getElementById('predictBtn');
    const btnText = document.getElementById('btnText');
    const debugDiv = document.getElementById('debug');
    
    // Drag events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt => {
        uploadArea.addEventListener(evt, e => {
            e.preventDefault();
            e.stopPropagation();
        });
    });
    
    ['dragenter', 'dragover'].forEach(evt => {
        uploadArea.addEventListener(evt, () => uploadArea.classList.add('dragover'));
    });
    
    ['dragleave', 'drop'].forEach(evt => {
        uploadArea.addEventListener(evt, () => uploadArea.classList.remove('dragover'));
    });
    
    uploadArea.addEventListener('drop', e => {
        uploadArea.classList.remove('dragover');
        const file = e.dataTransfer.files[0];
        if (file) handleFileSelect(file);
    });
    
    imageInput.addEventListener('change', e => {
        if (e.target.files[0]) handleFileSelect(e.target.files[0]);
    });
    
    function handleFileSelect(file) {
        if (!file.type.startsWith('image/')) {
            showDebug('❌ Please select an image file!', 'error');
            return;
        }
        if (file.size > 20 * 1024 * 1024) {
            showDebug('❌ File too large! Max 20MB', 'error');
            return;
        }
        
        fileNameDiv.textContent = `✅ ${file.name} (${(file.size/1024/1024).toFixed(1)}MB)`;
        fileNameDiv.classList.remove('opacity-0');
        predictBtn.disabled = false;
        btnText.innerHTML = `🔍 Analyze <strong>${file.name}</strong>`;
    }
    
    function showDebug(msg, type='info') {
        debugDiv.textContent = msg;
        debugDiv.className = `mt-6 p-4 bg-${type=='error'?'red':'blue'}-500/30 border-${type=='error'?'red':'blue'}-500/50 rounded-2xl text-lg font-medium`;
        debugDiv.classList.remove('hidden');
        setTimeout(() => debugDiv.classList.add('hidden'), 4000);
    }
    
    // Submit form
    document.getElementById('uploadForm').onsubmit = async e => {
        e.preventDefault();
        const file = imageInput.files[0];
        if (!file) return showDebug('❌ No file selected!', 'error');
        
        const formData = new FormData();
        formData.append('image', file);
        
        predictBtn.disabled = true;
        btnText.innerHTML = '<i class="fas fa-spinner fa-spin mr-4"></i>🔍 Detecting rocks...';
        
        try {
            showDebug('⏳ Uploading & Processing...');
            const res = await fetch('/predict', { method: 'POST', body: formData });
            const data = await res.json();
            
            if (res.ok && data.image) {
                currentResult = data;
                document.getElementById('result-img').src = data.image;
                document.getElementById('count').textContent = data.num_detections + ' objects detected';
                
                const detectionsDiv = document.getElementById('detections');
                if (data.detections?.length) {
                    detectionsDiv.innerHTML = data.detections.slice(0,8).map(d => 
                        `<div class="bg-white/20 backdrop-blur-sm p-8 rounded-3xl border-2 border-white/40 hover:border-white/60 hover:bg-white/40 transition-all group">
                            <div class="font-black text-2xl mb-3 text-center">${d.cls_name}</div>
                            <div class="text-3xl font-mono text-emerald-400 mb-4 text-center">${(d.conf*100).toFixed(1)}%</div>
                            <div class="text-sm opacity-75 font-mono bg-black/30 px-4 py-2 rounded-2xl text-center">
                                ${d.box.map(x=>Math.round(x)).join(', ')}
                            </div>
                        </div>`
                    ).join('');
                } else {
                    detectionsDiv.innerHTML = '<div class="col-span-full text-center py-20 opacity-50 text-2xl">No rocks detected 😔</div>';
                }
                
                document.getElementById('results').classList.remove('hidden');
                showDebug(`✅ Found ${data.num_detections} objects!`);
            } else {
                showDebug('❌ ' + (data.error || 'Detection failed'), 'error');
            }
        } catch(err) {
            showDebug('❌ Network error: ' + err.message, 'error');
            console.error(err);
        }
        
        predictBtn.disabled = false;
        btnText.innerHTML = '<i class="fas fa-magic mr-4"></i>🔍 Detect Rocks';
    };
    
    function downloadResult() {
        if (!currentResult?.image) return showDebug('No result to download', 'error');
        const a = document.createElement('a');
        a.href = currentResult.image;
        a.download = `rock_detection_${Date.now()}.png`;
        a.click();
        showDebug('💾 Downloaded!');
    }
    </script>
</body>
</html>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    print("🔄 New prediction request...")
    
    if 'image' not in request.files:
        print("❌ No image file")
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    if not file or file.filename == '':
        print("❌ Empty file")
        return jsonify({'error': 'No file selected'}), 400
    
    print(f"📁 Processing: {file.filename}")
    
    # Save file
    timestamp = int(time.time())
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{timestamp}_{filename}")
    
    try:
        file.save(filepath)
        print(f"💾 Saved: {filepath}")
        
        # Process
        img0 = Image.open(filepath).convert('RGB')
        print(f"🖼️ Image: {img0.size}")
        
        vis, detections = predict_image(
            loaded_model, img0, loaded_grid_anchors, loaded_class_names
        )
        
        # Encode to base64
        img_buffer = io.BytesIO()
        vis.save(img_buffer, format='PNG', quality=95)
        img_b64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
        
        # Cleanup
        os.remove(filepath)
        
        print(f"✅ Success: {len(detections)} detections")
        return jsonify({
            'image': f"data:image/png;base64,{img_b64}",
            'detections': detections,
            'num_detections': len(detections)
        })
        
    except Exception as e:
        print(f"❌ Error: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Rock Detector GUI...")
    print(f"📁 Model loaded: {model_path}")
    print(f"🖥️  Open: http://localhost:5000")
    print("✅ Ready! (Ctrl+C to stop)")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
