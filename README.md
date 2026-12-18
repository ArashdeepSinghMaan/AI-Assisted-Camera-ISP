# AI-Assisted Camera ISP
### Classical Image Signal Processing, Computational Photography and Edge AI Deployment

**Project:** AI-Assisted Camera ISP  
**Research Direction:** Intelligent Image Signal Processing for Camera Systems  
**Primary Domains:** Camera ISP · Computational Photography · Deep Learning · Computer Vision · Edge AI  
**Implementation:** Python · C++ · OpenCV · PyTorch · ONNX · TensorRT

---

## Quick Start and Current Results

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python -m scripts.make_synthetic_dataset          # ~35 s, 288 MB synthetic IMX135-style RAW set
python -m experiments.run_classical               # phases 1-4 + adaptive ISP + full pipeline (~10 min, 2 cores)
python -m experiments.train_denoiser              # neural denoiser (~10 min CPU)
python -m experiments.deploy_benchmark            # ONNX FP32 / INT8 benchmark
python scripts/make_figures.py
pytest tests                                      # 43 tests
```

Headline results (full details and caveats in **[RESULTS.md](RESULTS.md)**; all data synthetic so far):

| Stage | Result |
|---|---|
| Sensor characterization | Noise profile recovers full well 4526 e⁻ (true 4500), read noise 2.53 e⁻ (true 2.5) |
| Dead-pixel correction | Noise-aware threshold: precision 1.00 at every ISO (fixed threshold: 0.015 at ISO 6400) |
| Lens shading | Radial model: residual non-uniformity 8.1 % → 0.20 % |
| Demosaicing | Malvar-He-Cutler 35.4 dB vs bilinear 31.3 dB |
| White balance | Best statistical estimator (White Patch) 4.4° mean angular error |
| Colour correction | ColorChecker ΔE2000 5.73 → 0.22 |
| Adaptive denoising | Gain-driven NLM within 0.6 dB of a per-image oracle; +7.4 dB over fixed NLM at ISO 6400 |
| Neural denoising | 58k-parameter TinyDnCNN: +0.9 dB over adaptive NLM at ISO 100, −1.75 dB at ISO 1600 |
| Edge deployment | ONNX Runtime INT8: 3.4× faster than PyTorch eager, 3× smaller, −0.09 dB |

---

## 1. Overview

This project aims to develop a modular, research-oriented **AI-Assisted Image Signal Processing (ISP) framework** that combines conventional camera processing algorithms with deep-learning-based image enhancement and computational photography techniques.

The framework investigates how traditional ISP algorithms and neural networks can be integrated to produce high-quality images while satisfying the computational constraints of real-time camera systems.

The development begins with sensor-domain RAW processing and progressively extends towards learning-based imaging algorithms, intelligent camera processing, and hardware-aware deployment.

The project also retains its original research direction: investigating how adaptive image processing can improve camera-based perception under challenging outdoor environmental conditions.

### Primary Research Objective

> Develop an end-to-end camera processing framework that combines classical signal processing and AI-based imaging algorithms to improve image quality, computational efficiency, and robustness under varying imaging conditions.

---

## 2. Research Motivation

Modern camera systems must operate under diverse illumination and environmental conditions.

Camera images can suffer from:

- Sensor noise and readout noise
- Low-light degradation
- Motion blur
- Overexposure and underexposure
- High dynamic range scenes
- Incorrect white balance
- Color distortion
- Loss of fine image details
- Lens shading and optical imperfections
- Weather-related degradation

Traditional camera ISPs address these problems through carefully designed signal-processing algorithms.

However, conventional processing pipelines often rely on predefined algorithms and manually tuned parameters.

Recent developments in deep learning and computational photography introduce opportunities to improve individual ISP stages through learned image reconstruction, enhancement, and scene-aware processing.

This project investigates the integration of both approaches.

---

## 3. Project Objectives

The project is organized around five primary objectives.

### Objective 1: Develop a Classical Camera ISP

Implement and evaluate fundamental camera processing algorithms, starting from sensor RAW data and reconstructing a display-ready RGB image.

### Objective 2: Investigate AI-Assisted Imaging

Explore neural-network-based approaches for image denoising, super-resolution, low-light enhancement, HDR reconstruction, and intelligent image processing.

### Objective 3: Develop Adaptive Camera Processing

Investigate scene-aware processing strategies that dynamically adjust imaging parameters according to illumination, exposure, and environmental conditions.

### Objective 4: Optimize for Edge Deployment

Convert trained neural networks into optimized inference formats and investigate quantization, latency, memory consumption, and hardware acceleration.

### Objective 5: Evaluate Image Quality and Perception

Establish quantitative evaluation methodologies for measuring image quality, computational efficiency, and downstream computer vision performance.

---

## 4. Overall System Architecture

The proposed architecture consists of five major processing layers.

```text
                 CAMERA SENSOR / RAW DATA
                           |
                           v
                +----------------------+
                |   RAW DATA INGESTION |
                |                      |
                | RAW Reader           |
                | Metadata Reader      |
                | Bayer Configuration  |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | CLASSICAL RAW ISP    |
                |                      |
                | Black-Level Correction
                | Dead Pixel Correction
                | Lens Shading Correction
                | Bayer Demosaicing     |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | CLASSICAL RGB ISP    |
                |                      |
                | White Balance         |
                | Color Correction      |
                | Denoising             |
                | Gamma Correction      |
                | Tone Mapping          |
                | Sharpening            |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | AI-ASSISTED ISP       |
                |                      |
                | Neural Denoising      |
                | Super Resolution      |
                | Low-Light Enhancement |
                | HDR Reconstruction    |
                | Scene Analysis        |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | OUTPUT IMAGE          |
                |                      |
                | Linear / Display RGB  |
                | Enhanced Image        |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | EVALUATION & DEPLOYMENT
                |                      |
                | Image Quality         |
                | Model Performance     |
                | Latency               |
                | Memory                |
                | Quantization          |
                +----------------------+
```

**Architecture note:** The diagram represents the intended system architecture, not a claim that every stage has already been implemented. Individual algorithms may operate in RAW, linear RGB, or display-referred RGB depending on their mathematical requirements.

---

## 5. Classical Camera ISP

The classical ISP forms the foundation of this project.

### 5.1 RAW Data Ingestion

Read and validate sensor RAW data while preserving the original sensor representation.

Responsibilities:

- RAW file parsing
- Image dimension validation
- Data type validation
- Bayer pattern configuration
- Camera metadata extraction
- Frame-level validation

### 5.2 Black-Level Correction

Remove the sensor's black-level offset.

\[
I_{\text{corrected}}(x,y)
=
I_{\text{raw}}(x,y)-B(x,y)
\]

The implementation must account for the calibrated sensor black level and avoid invalid negative values.

### 5.3 Dead Pixel Correction

Identify defective sensor pixels and reconstruct their values using neighboring valid samples.

Investigate:

- Dead pixels
- Stuck pixels
- Hot pixels
- Isolated defective pixels
- Clustered defects

### 5.4 Lens Shading Correction

Compensate for spatial variations in illumination caused by lens and sensor characteristics.

\[
I_{\text{corrected}}(x,y,c)
=
I_{\text{input}}(x,y,c)
\cdot G(x,y,c)
\]

where \(G\) represents the spatial and channel-dependent correction gain.

### 5.5 CFA Interpolation / Demosaicing

Reconstruct a full-resolution RGB image from the Bayer color filter array.

Investigate:

- Bilinear interpolation
- Edge-aware interpolation
- Malvar-He-Cutler demosaicing
- OpenCV demosaicing implementations
- Advanced demosaicing approaches

### 5.6 White Balance

Estimate the scene illuminant and correct color-channel responses.

Investigate:

- Gray World
- White Patch
- Gray Edge
- Metadata-assisted white balance
- Learning-based white balance

### 5.7 Color Correction

Apply color correction using a calibrated or estimated color correction matrix.

\[
\begin{bmatrix}
R'\\G'\\B'
\end{bmatrix}
=
M
\begin{bmatrix}
R\\G\\B
\end{bmatrix}
\]

### 5.8 Noise Reduction

Investigate noise removal while preserving edges and fine image details.

Separate processing for:

- Luma noise
- Chroma noise
- Spatial noise
- Sensor-dependent noise

### 5.9 Gamma and Tone Mapping

Investigate nonlinear intensity transformation and dynamic-range compression.

### 5.10 Color Space Processing

Explore conversion between RGB, YCbCr, HSV, and other useful color representations.

### 5.11 Sharpening and Anti-Aliasing

Implement controlled detail enhancement and investigate aliasing suppression.

---

## 6. AI-Assisted Image Processing

The second major component introduces deep learning into the camera processing pipeline.

### 6.1 Neural Image Denoising

Investigate learned denoising models for removing sensor noise while retaining texture and edge information.

Candidate architectures:

- DnCNN
- FFDNet
- Restormer
- NAFNet

Research questions:

- Can neural denoising outperform conventional filters?
- How does denoising affect fine image details?
- Can models operate directly on RAW Bayer data?
- What is the computational cost of neural denoising?

### 6.2 Super-Resolution

Investigate neural image reconstruction for recovering high-frequency details.

Candidate architectures:

- ESPCN
- EDSR
- RCAN
- Real-ESRGAN

### 6.3 Low-Light Enhancement

Investigate enhancement techniques for poorly illuminated scenes.

Candidate architectures:

- Zero-DCE
- Retinex-based deep learning approaches
- EnlightenGAN

### 6.4 HDR Reconstruction

Investigate high dynamic range reconstruction and multi-exposure image fusion.

Research areas:

- Exposure fusion
- Highlight reconstruction
- Shadow recovery
- Multi-frame HDR
- Learned HDR reconstruction

### 6.5 Scene Understanding

Investigate intelligent camera processing using scene information.

Potential tasks:

- Scene classification
- Illumination estimation
- Weather classification
- Exposure estimation
- Scene-aware ISP parameter prediction

**Important:** These are planned research directions and candidate methods. Their inclusion does not imply completed implementations or measured performance.

---

## 7. Adaptive ISP

A central research direction is the development of an adaptive ISP that modifies processing parameters according to scene characteristics.

Conventional processing:

```text
Input Image
     |
     v
Fixed ISP Parameters
     |
     v
Processed Image
```

Proposed adaptive processing:

```text
                Input Image
                     |
                     v
              Scene Analysis
                     |
          +----------+----------+
          |          |          |
          v          v          v
      Lighting    Exposure   Environment
      Estimation  Estimation Classification
          |          |          |
          +----------+----------+
                     |
                     v
              ISP Parameter
                 Prediction
                     |
                     v
              Adaptive ISP
                     |
                     v
              Processed Image
```

Potential adaptive parameters:

- Denoising strength
- White balance gains
- Gamma
- Tone mapping parameters
- Contrast
- Sharpening strength
- Exposure compensation

Both rule-based and learning-based adaptive approaches will be investigated.

---

## 8. Edge AI Deployment

An important objective is to move beyond model training and investigate efficient deployment.

### Proposed Deployment Pipeline

```text
       PyTorch Model
             |
             v
          ONNX
             |
             v
     Model Optimization
             |
             v
       Quantization
             |
             v
      Inference Backend
             |
       +-----+------+
       |            |
       v            v
     GPU/NPU       CPU
       |            |
       +-----+------+
             |
             v
       Performance
        Evaluation
```

Areas of investigation:

- PyTorch model development
- ONNX export
- FP32 inference
- FP16 inference
- INT8 quantization
- Model compression
- C++ inference integration
- GPU/NPU/DSP acceleration
- Memory profiling
- Real-time performance optimization

Hardware-specific implementations will be documented separately.

---

## 9. Evaluation Methodology

Every processing algorithm should be evaluated quantitatively rather than relying exclusively on visual inspection.

| Evaluation category | Metrics |
|---|---|
| Image reconstruction | PSNR, SSIM |
| Perceptual quality | LPIPS |
| Color accuracy | ΔE2000 |
| Noise reduction | SNR, noise variance |
| HDR | Dynamic range, clipping analysis |
| Super-resolution | PSNR, SSIM |
| Object detection | Precision, Recall, mAP |
| Segmentation | IoU, mIoU |
| Runtime | Latency, FPS |
| Resource consumption | Memory, CPU/GPU utilization |

Metrics must be selected according to the particular processing task and the availability of suitable ground-truth references.

### Experimental Comparison

Each relevant algorithm will be evaluated against:

1. Original input
2. Classical ISP implementation
3. AI-assisted implementation
4. Optimized deployment implementation

The objective is to understand the trade-offs between image quality, computational complexity, and deployment efficiency.

---

## 10. Dataset and Camera Data

The project uses camera sensor data and real-world imaging datasets.

### Current RAW Data Research

**Sensor:** Sony IMX135

**Dataset:** INTEL-TAU camera dataset

Representative sensor characteristics used in the existing experiments:

| Parameter | Value |
|---|---|
| RAW resolution | 3264 × 2448 |
| Data type | uint16 |
| Bayer pattern | GRBG |
| RAW format | Plain16 |
| Metadata | Exposure, gain and camera parameters |

Dataset components include:

```text
frame_001/
├── frame_001.plain16
├── frame_001.meta
├── frame_001.wp
├── frame_001.ccm
└── frame_001.jpg
```

The RAW data and associated metadata provide a foundation for sensor-domain processing and camera characterization.

Additional datasets may be introduced for denoising, low-light enhancement, HDR, super-resolution, and computational photography.

---

## 11. Project Structure

Implemented layout (stage modules are grouped by domain rather than one folder per stage):

```text
Camera-ISP/
├── README.md · RESULTS.md · requirements.txt
├── camera_isp/
│   ├── io/              raw_reader.py (Plain16 + validation), metadata_reader.py (.meta/.wp/.ccm)
│   ├── raw/             bayer.py (CFA geometry, masks, plane split/merge, mosaic)
│   ├── calibration/     noise_profile.py (photon-transfer noise model)
│   ├── isp/             raw_stages.py (BLC, DPC, LSC), demosaicing.py, rgb_stages.py
│   │                    (WB, CCM, gamma, tone mapping, colour spaces, denoising, sharpening)
│   ├── ai/              denoiser.py (TinyDnCNN, noise-level conditioned)
│   ├── deployment/      onnx_export.py (ONNX export, INT8 quantisation, tiled inference)
│   ├── evaluation/      metrics.py (PSNR, SSIM, ΔE2000, detection scores)
│   ├── synthetic/       sensor_sim.py (inverse-ISP RAW simulator, ColorChecker)
│   └── pipeline.py      end-to-end ISP with per-stage timing and adaptive mode
├── experiments/         run_classical.py, train_denoiser.py, deploy_benchmark.py, common.py, detail_set.py
├── scripts/             make_synthetic_dataset.py, make_figures.py
├── tests/               43 pytest tests
├── models/              tiny_dncnn.pt, tiny_dncnn_fp32.onnx, tiny_dncnn_int8.onnx
├── results/             classical/, ai/, deployment/ (JSON) and figures/ (PNG)
├── datasets/            generated by scripts/ (not committed)
├── cpp/                 placeholder for Phase 9 C++ ports
└── docs/
```

---

## 12. Development Roadmap

| Phase | Development objective | Status |
|---|---|---|
| Phase 1 | Dataset and camera signal characterization | Done on synthetic data (noise profile, black level, PTC) |
| Phase 2 | RAW ingestion and validation | Completed, tested |
| Phase 3 | RAW/Bayer signal processing | Done: BLC, noise-aware DPC, grid and radial LSC |
| Phase 4 | Classical ISP completion and integration | Done: full pipeline evaluated at 3264×2448 |
| Phase 5 | AI-assisted image denoising | First result: TinyDnCNN vs classical |
| Phase 6 | Super-resolution and low-light enhancement | Planned |
| Phase 7 | HDR and computational photography | Planned (single-frame tone mapping only) |
| Phase 8 | Adaptive ISP development | First result: rule-based gain-adaptive denoising |
| Phase 9 | C++ and optimized model deployment | Partial: ONNX FP32/INT8 on CPU; C++, FP16, TensorRT pending |
| Phase 10 | Integrated evaluation and benchmarking | Partial: PSNR/SSIM/ΔE2000/angular error/runtime |

All validation so far uses synthetic IMX135-style frames; re-running on real INTEL-TAU data is the next milestone.
Phase status will be updated only after implementation and validation.

---

## 13. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, C++ |
| Numerical computing | NumPy |
| Image processing | OpenCV, SciPy |
| Deep learning | PyTorch, TensorFlow |
| Model interoperability | ONNX |
| GPU inference | TensorRT |
| Visualization | Matplotlib |
| Testing | pytest |
| Version control | Git |

Hardware-specific deployment tools will depend on the target accelerator.

---

## 14. Engineering Principles

The project follows the following principles:

**1. Modular design**

Each ISP algorithm should be independently testable and reusable.

**2. Reproducible experiments**

Dataset versions, processing parameters, model configurations, and evaluation results should be recorded.

**3. Sensor-domain correctness**

RAW processing must preserve appropriate bit depth, Bayer geometry, signal representation, and calibration information.

**4. Quantitative validation**

Image enhancement must be supported by meaningful measurements and controlled experiments.

**5. Deployment awareness**

Algorithms should be designed with memory, latency, throughput, and hardware limitations in mind.

**6. Classical and AI comparison**

Learning-based approaches should be compared against suitable conventional algorithms.

---

## 15. Long-Term Vision

The long-term objective is to develop an intelligent camera processing framework capable of combining:

- Sensor-aware RAW reconstruction
- Classical image signal processing
- Learning-based image restoration
- Computational photography
- Scene-adaptive processing
- Hardware-accelerated inference

The framework will investigate how AI can improve conventional ISP algorithms without ignoring the engineering constraints of real camera systems.

The ultimate goal is to build a modular, measurable, and deployment-oriented AI-assisted camera ISP suitable for research and practical camera-system development.

---

## 16. Acknowledgement

This project builds upon research and development in camera image processing, computational photography, deep learning, and embedded vision.

It also extends the original research direction of adaptive image processing for robust outdoor robotic perception.

---

**Project maintained for research and engineering development in AI-assisted camera imaging.**