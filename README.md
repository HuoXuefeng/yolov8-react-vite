# YOLOv8 分割（浏览器端推理，Vite + React）

基于 onnxruntime-web（WASM 后端）与 OpenCV.js，在浏览器中完成 YOLOv8 分割（抠图）推理与可视化。该项目将开源 Demo 的主要逻辑迁移整合进 Vite 创建的 React 应用，完成图片导入、前处理、推理、NMS/Mask 后处理与渲染。

- 前端框架：React + Vite
- 推理引擎：onnxruntime-web（WASM）
- 视觉处理：OpenCV.js
- 模型：YOLOv8n-seg.onnx + NMS 自定义 ONNX + Mask 自定义 ONNX

示例效果：导入图片后，浏览器内直接给出目标分割 mask 叠加与检测框。

## 迁移与改造说明

本项目的核心工作是“将开源 YOLOv8 分割 Demo 的主要逻辑迁移到 Vite + React 项目中，并确保在浏览器端完成推理”。迁移与改造点包括：

1. 项目基架迁移到 Vite

- 使用 Vite 初始化 React 项目，整合 onnxruntime-web 的 WASM 资源以及 OpenCV.js 的静态资源。
- 调整开发与生产构建路径，确保 WASM 正确以 application/wasm MIME 类型加载。

1. 模型与推理管线对接

- 同步原 Demo 的三模型设计：主检测分割模型（yolov8n-seg.onnx）、NMS 后处理模型（nms-yolov8.onnx）与 Mask 生成模型（mask-yolov8-seg.onnx）。
- 统一 onnxruntime-web 环境配置：设置 wasmPaths、线程数、SIMD 选项，创建 net/nms/mask 三个 InferenceSession，并加入 warmup。

1. OpenCV.js 集成与预处理适配

- 统一使用全局 window.cv 的 OpenCV.js（通过 script 标签加载），并在 React 启动时等待 OpenCV 运行时就绪。
- 由于某些 OpenCV.js 构建不包含 imgcodecs，移除对 cv.imread/cv.matFromImageData 的依赖，采用“Canvas 读取像素 → 手动拷贝到 cv.Mat”的通用实现，保证最小构建也可用。
- 保持与原 Demo 一致的预处理流程：
  - RGBA → BGR 转换
  - 按 stride 进行尺寸对齐与 resize
  - padding 到正方形
  - blobFromImage 归一化与通道顺序（swapRB=true，输出 NCHW、RGB）以适配 YOLOv8 ONNX 输入

1. 后处理与可视化

- 复用原 Demo 的 NMS 与 Mask ONNX 后处理流程，生成最终的检测框和分割掩膜。
- 使用 Canvas 渲染：先绘制 mask 叠加，再绘制检测框与标签，结果即时显示在浏览器里。

1. 健壮性与调试

- 对下载、会话创建与推理阶段增加日志与错误提示，便于定位问题。
- 支持在开发期将 session 挂载到 window.__session，方便控制台检查 inputNames/outputNames 与运行输出。

## 目录结构

- public/
  - model/
    - yolov8n-seg.onnx
    - nms-yolov8.onnx
    - mask-yolov8-seg.onnx
  - ort-wasm/  ← 拷贝 onnxruntime-web 的 wasm 资源
  - opencv/
    - opencv.js
    - opencv.wasm
  - sample.png  ← 示例图片（可选）
- src/
  - App.jsx           ← UI、模型加载、事件绑定
  - main.jsx          ← onnxruntime-web 环境配置（wasmPaths 等）
  - utils/
    - detect.jsx      ← 预处理、推理、NMS/Mask 后处理、渲染（迁移与适配的核心）
    - renderBox.js    ← 绘制检测框与标签
    - labels.json     ← 类别标签（自定义模型需同步修改）
    - download.js     ← 资源下载工具（带进度与错误处理）

## 资源放置与路径约定

- onnxruntime-web wasm 路径
  - 在 src/main.jsx 中设置：
    - ort.env.wasm.wasmPaths = "/ort-wasm/"
  - 将 onnxruntime-web/dist 里的 *.wasm 拷贝到 public/ort-wasm/
- OpenCV.js
  - 在 public/opencv 放置 opencv.js 与 opencv.wasm
  - 在 index.html 中以 script 标签引入：
    - <script src="/opencv/opencv.js" async></script>
  - 应用启动时会等待 window.cv 初始化。
- 模型文件
  - 将 yolov8n-seg.onnx、nms-yolov8.onnx、mask-yolov8-seg.onnx 放到 public/model/
  - App.jsx 中配置 baseModelURL="/model" 与 modelName、inputShape 等。

