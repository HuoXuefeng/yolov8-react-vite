// 统一使用全局 window.cv
import { Tensor } from "onnxruntime-web";
import { renderBoxes, Colors } from "./renderBox";
import labels from "./labels.json";

const colors = new Colors();
const numClass = labels.length;

function getCV() {
  const cv = window.cv;
  if (!cv) throw new Error("OpenCV (window.cv) not available");
  return cv;
}

/**
 * Detect Image
 */
export const detectImage = async (
  image,
  canvas,
  session,
  topk,
  iouThreshold,
  scoreThreshold,
  inputShape
) => {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);

  const [modelWidth, modelHeight] = inputShape.slice(2);
  const maxSize = Math.max(modelWidth, modelHeight);

  const [input, xRatio, yRatio] = preprocessing(image, modelWidth, modelHeight);

  const tensor = new Tensor("float32", input.data32F, inputShape);
  const config = new Tensor(
    "float32",
    new Float32Array([numClass, topk, iouThreshold, scoreThreshold])
  );

  const { output0, output1 } = await session.net.run({ images: tensor });
  const { selected } = await session.nms.run({ detection: output0, config });

  const boxes = [];
  let overlay = new Tensor("uint8", new Uint8Array(modelHeight * modelWidth * 4), [
    modelHeight,
    modelWidth,
    4,
  ]);

  for (let idx = 0; idx < selected.dims[1]; idx++) {
    const row = selected.data.slice(idx * selected.dims[2], (idx + 1) * selected.dims[2]);

    let box = row.slice(0, 4); // [cx, cy, w, h] (model scale)
    const scores = row.slice(4, 4 + numClass);
    const score = Math.max(...scores);
    const label = scores.indexOf(score);
    const color = colors.get(label);

    // cxcywh -> xywh (model scale)
    box = overflowBoxes(
      [box[0] - 0.5 * box[2], box[1] - 0.5 * box[3], box[2], box[3]],
      maxSize
    );

    // upscale to original image scale
    const [x, y, w, h] = overflowBoxes(
      [
        Math.floor(box[0] * xRatio),
        Math.floor(box[1] * yRatio),
        Math.floor(box[2] * xRatio),
        Math.floor(box[3] * yRatio),
      ],
      maxSize
    );

    boxes.push({
      label: labels[label],
      probability: score,
      color,
      bounding: [x, y, w, h],
    });

    const mask = new Tensor(
      "float32",
      new Float32Array([...box, ...row.slice(4 + numClass)])
    );
    const maskConfig = new Tensor(
      "float32",
      new Float32Array([maxSize, x, y, w, h, ...Colors.hexToRgba(color, 120)])
    );

    const { mask_filter } = await session.mask.run({
      detection: mask,
      mask: output1,
      config: maskConfig,
      overlay,
    });

    overlay = mask_filter;
  }

  const mask_img = new ImageData(new Uint8ClampedArray(overlay.data), modelHeight, modelWidth);
  ctx.putImageData(mask_img, 0, 0);
  renderBoxes(ctx, boxes);

  input.delete();
};

/**
 * 预处理（基于 window.cv）
 */
const preprocessing = (source, modelWidth, modelHeight, stride = 32) => {
  const cv = getCV();

  // 1) Canvas -> ImageData -> Mat (CV_8UC4 RGBA)
  const srcRGBA = readImageToMat(source);

  // 2) RGBA -> BGR
  const matC3 = new cv.Mat(srcRGBA.rows, srcRGBA.cols, cv.CV_8UC3);
  cv.cvtColor(srcRGBA, matC3, cv.COLOR_RGBA2BGR);

  // 3) stride 对齐后 resize
  const [w, h] = divStride(stride, matC3.cols, matC3.rows);
  cv.resize(matC3, matC3, new cv.Size(w, h));

  // 4) pad 到正方形
  const maxSize = Math.max(matC3.rows, matC3.cols);
  const xPad = maxSize - matC3.cols;
  const yPad = maxSize - matC3.rows;
  const xRatio = maxSize / matC3.cols;
  const yRatio = maxSize / matC3.rows;
  const matPad = new cv.Mat();
  cv.copyMakeBorder(matC3, matPad, 0, yPad, 0, xPad, cv.BORDER_CONSTANT);

  // 5) blobFromImage（归一化 + resize 到模型输入，swapRB=true -> RGB）
  const input = cv.blobFromImage(
    matPad,
    1 / 255.0,
    new cv.Size(modelWidth, modelHeight),
    new cv.Scalar(0, 0, 0),
    true,
    false
  );

  // 释放
  srcRGBA.delete();
  matC3.delete();
  matPad.delete();

  return [input, xRatio, yRatio];
};

/**
 * 通过 Canvas 读入图像并转为 cv.Mat(CV_8UC4)
 */
function readImageToMat(imgEl) {
  const cv = getCV();
  const w = imgEl.naturalWidth || imgEl.width;
  const h = imgEl.naturalHeight || imgEl.height;

  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const ictx = off.getContext("2d", { willReadFrequently: true });
  ictx.drawImage(imgEl, 0, 0, w, h);
  const imageData = ictx.getImageData(0, 0, w, h);

  return imageDataToMat(imageData);
}

/**
 * 将 ImageData 拷贝到 cv.Mat(CV_8UC4)
 */
function imageDataToMat(imageData) {
  const cv = getCV();
  const { data, width, height } = imageData; // Uint8ClampedArray (RGBA)
  const mat = new cv.Mat(height, width, cv.CV_8UC4);
  mat.data.set(data); // TypedArray 直接复制
  return mat;
}

const divStride = (stride, width, height) => {
  if (width % stride !== 0) {
    if (width % stride >= stride / 2) width = (Math.floor(width / stride) + 1) * stride;
    else width = Math.floor(width / stride) * stride;
  }
  if (height % stride !== 0) {
    if (height % stride >= stride / 2) height = (Math.floor(height / stride) + 1) * stride;
    else height = Math.floor(height / stride) * stride;
  }
  return [width, height];
};

const overflowBoxes = (box, maxSize) => {
  box[0] = box[0] >= 0 ? box[0] : 0;
  box[1] = box[1] >= 0 ? box[1] : 0;
  box[2] = box[0] + box[2] <= maxSize ? box[2] : maxSize - box[0];
  box[3] = box[1] + box[3] <= maxSize ? box[3] : maxSize - box[1];
  return box;
};

window.detectImage = detectImage;