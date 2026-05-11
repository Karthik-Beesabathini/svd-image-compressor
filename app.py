import os
import io
import uuid
import json
import time
import numpy as np
import cv2
from flask import Flask, request, jsonify, send_file, render_template, send_from_directory
from werkzeug.utils import secure_filename
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['COMPRESSED_FOLDER'] = 'static/compressed'
app.secret_key = 'svd-compression-secret'

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def svd_compress_channel(channel, k):
    """Apply SVD compression to a single image channel."""
    U, sigma, Vt = np.linalg.svd(channel.astype(np.float64), full_matrices=False)
    k = min(k, len(sigma))
    U_k = U[:, :k]
    sigma_k = np.diag(sigma[:k])
    Vt_k = Vt[:k, :]
    reconstructed = U_k @ sigma_k @ Vt_k
    return np.clip(reconstructed, 0, 255).astype(np.uint8), sigma

def compress_image(image_path, k, output_path):
    """Compress image using optimized SVD."""

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Could not read image")

    # =========================
    # Resize huge images
    # =========================
    max_dimension = 1000

    h, w = img.shape[:2]

    if max(h, w) > max_dimension:
        scale = max_dimension / max(h, w)

        new_w = int(w * scale)
        new_h = int(h * scale)

        img = cv2.resize(img, (new_w, new_h))

    # =========================
    # Convert BGR → RGB
    # =========================
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # =========================
    # Split channels
    # =========================
    channels = cv2.split(img_rgb)

    compressed_channels = []
    all_sigmas = []

    for ch in channels:

        # Normalize
        ch = ch.astype(np.float32)

        # SVD
        U, sigma, Vt = np.linalg.svd(ch, full_matrices=False)

        # Prevent invalid k
        k_safe = min(k, len(sigma))

        # Reduced matrices
        U_k = U[:, :k_safe]
        sigma_k = np.diag(sigma[:k_safe])
        Vt_k = Vt[:k_safe, :]

        # Reconstruction
        compressed_ch = U_k @ sigma_k @ Vt_k

        compressed_ch = np.clip(compressed_ch, 0, 255)

        compressed_channels.append(
            compressed_ch.astype(np.uint8)
        )

        all_sigmas.append(sigma)

    # =========================
    # Merge channels
    # =========================
    compressed_rgb = cv2.merge(compressed_channels)

    compressed_bgr = cv2.cvtColor(
        compressed_rgb,
        cv2.COLOR_RGB2BGR
    )

    # =========================
    # Save with REAL compression
    # =========================
    ext = os.path.splitext(output_path)[1].lower()

    if ext in ['.jpg', '.jpeg']:

        cv2.imwrite(
            output_path,
            compressed_bgr,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                40
            ]
        )

    else:

        cv2.imwrite(
            output_path,
            compressed_bgr,
            [
                cv2.IMWRITE_PNG_COMPRESSION,
                9
            ]
        )

    # =========================
    # Metrics
    # =========================
    original_gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    compressed_gray = cv2.cvtColor(
        compressed_bgr,
        cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    psnr_val = psnr(
        original_gray,
        compressed_gray,
        data_range=255
    )

    ssim_val = ssim(
        original_gray,
        compressed_gray,
        data_range=255
    )

    h, w = img.shape[:2]

    max_k = min(h, w)

    return {
        'psnr': round(float(psnr_val), 2),
        'ssim': round(float(ssim_val), 4),
        'max_k': max_k,
        'image_shape': [h, w],
        'singular_values': [
            float(s)
            for s in all_sigmas[0][:50]
        ]
    }

def get_best_k_suggestion(image_path):
    """Suggest best k value that balances quality and compression."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 50
    _, sigma, _ = np.linalg.svd(img.astype(np.float64), full_matrices=False)
    total_energy = np.sum(sigma ** 2)
    cumulative = np.cumsum(sigma ** 2) / total_energy
    k_90 = int(np.searchsorted(cumulative, 0.90)) + 1
    k_95 = int(np.searchsorted(cumulative, 0.95)) + 1
    return {'k_90': k_90, 'k_95': k_95, 'max_k': len(sigma)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if not file or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    uid = str(uuid.uuid4())[:8]
    ext = file.filename.rsplit('.', 1)[1].lower()
    filename = f"{uid}.{ext}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(upload_path)
    
    original_size = os.path.getsize(upload_path)
    suggestion = get_best_k_suggestion(upload_path)
    img = cv2.imread(upload_path)
    h, w = img.shape[:2]
    
    return jsonify({
        'success': True,
        'filename': filename,
        'original_size': original_size,
        'original_size_kb': round(original_size / 1024, 1),
        'dimensions': [w, h],
        'suggestion': suggestion
    })

@app.route('/compress', methods=['POST'])
def compress():
    data = request.get_json()
    filename = data.get('filename')
    k = max(20, int(data.get('k', 50)))
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(upload_path):
        return jsonify({'error': 'File not found'}), 404
    
    ext = filename.rsplit('.', 1)[1].lower()
    compressed_name = f"compressed_{filename.rsplit('.', 1)[0]}_k{k}.{ext}"
    compressed_path = os.path.join(app.config['COMPRESSED_FOLDER'], compressed_name)
    
    try:
        start = time.time()
        metrics = compress_image(upload_path, k, compressed_path)
        elapsed = round((time.time() - start) * 1000, 1)
        
        original_size = os.path.getsize(upload_path)
        compressed_size = os.path.getsize(compressed_path)
        ratio = round(compressed_size / original_size, 2)
        reduction = max(
    0,
    round((1 - compressed_size / original_size) * 100, 1)
)
        
        return jsonify({
            'success': True,
            'compressed_filename': compressed_name,
            'original_size': original_size,
            'compressed_size': compressed_size,
            'original_size_kb': round(original_size / 1024, 1),
            'compressed_size_kb': round(compressed_size / 1024, 1),
            'compression_ratio': ratio,
            'reduction_percent': reduction,
            'psnr': metrics['psnr'],
            'ssim': metrics['ssim'],
            'max_k': metrics['max_k'],
            'processing_time_ms': elapsed,
            'singular_values': metrics['singular_values']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch_compress', methods=['POST'])
def batch_compress():
    data = request.get_json()
    filename = data.get('filename')
    k_values = data.get('k_values', [10, 25, 50, 100, 150])
    
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(upload_path):
        return jsonify({'error': 'File not found'}), 404
    
    results = []
    ext = filename.rsplit('.', 1)[1].lower()
    original_size = os.path.getsize(upload_path)
    
    for k in k_values:
        compressed_name = f"batch_{filename.rsplit('.', 1)[0]}_k{k}.{ext}"
        compressed_path = os.path.join(app.config['COMPRESSED_FOLDER'], compressed_name)
        try:
            metrics = compress_image(upload_path, k, compressed_path)
            comp_size = os.path.getsize(compressed_path)
            results.append({
                'k': k,
                'filename': compressed_name,
                'size_kb': round(comp_size / 1024, 1),
                'reduction': round((1 - comp_size / original_size) * 100, 1),
                'psnr': metrics['psnr'],
                'ssim': metrics['ssim']
            })
        except:
            pass
    
    return jsonify({'success': True, 'results': results})

@app.route('/static/compressed/<filename>')
def serve_compressed(filename):
    return send_from_directory(app.config['COMPRESSED_FOLDER'], filename)

@app.route('/static/uploads/<filename>')
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/download/<filename>')
def download(filename):
    path = os.path.join(app.config['COMPRESSED_FOLDER'], filename)
    if not os.path.exists(path):
        return "File not found", 404
    return send_file(path, as_attachment=True, download_name=f"svd_compressed_{filename}")

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['COMPRESSED_FOLDER'], exist_ok=True)
    app.run(debug=True, port=5000)