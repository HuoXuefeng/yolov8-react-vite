import React, { useEffect, useRef, useState } from "react";
import * as ort from "onnxruntime-web";
import { Tensor, InferenceSession } from "onnxruntime-web";
import Loader from "./components/loader";
import { detectImage } from "./utils/detect";
import { download } from "./utils/download";
import "./style/App.css";

ort.env.wasm.wasmPaths = "/ort-wasm/"; // 指向 public 里的 wasm
ort.env.wasm.numThreads = 1;           // 禁用线程，避免选择 *-threaded 变体
ort.env.wasm.proxy = false;
ort.env.wasm.simd = true;

const BASE_URL = "/";

console.log("[boot] ort wasmPaths =", ort.env.wasm.wasmPaths);

// 使用 window.cv 等待 OpenCV 初始化（带超时 + 更健壮的判定）
let opencvReadyPromise = null;
function waitForOpenCV(timeoutMs = 15000) {
  if (!opencvReadyPromise) {
    console.log("[opencv] waiting for OpenCV runtime via window.cv ...");
    opencvReadyPromise = new Promise((resolve, reject) => {
      const start = Date.now();
      let done = false;

      const finishOk = () => {
        if (!done) {
          done = true;
          console.log("[opencv] runtime initialized in", Date.now() - start, "ms");
          resolve();
        }
      };
      const finishErr = (e) => {
        if (!done) {
          done = true;
          console.error("[opencv] runtime failed:", e);
          reject(e);
        }
      };

      const timer = setTimeout(() => {
        finishErr(new Error("OpenCV.js initialization timeout"));
      }, timeoutMs);

      function checkReady() {
        try {
          const cv = window.cv;
          if (cv && (cv.ready || (typeof cv.Mat === "function" && typeof cv.imread === "function"))) {
            clearTimeout(timer);
            finishOk();
            return;
          }
          if (cv && typeof cv.onRuntimeInitialized === "function") {
            cv.onRuntimeInitialized = () => {
              clearTimeout(timer);
              finishOk();
            };
          }
        } catch (e) {
          clearTimeout(timer);
          finishErr(e);
          return;
        }
        if (!done) setTimeout(checkReady, 100);
      }

      checkReady();
    });
  }
  return opencvReadyPromise;
}

// 仅跑一次：创建 ONNX sessions（下载 .onnx 并预热）
let sessionsPromise = null;
async function initSessions(setLoading, modelName, modelInputShape) {
  if (sessionsPromise) return sessionsPromise;

  sessionsPromise = (async () => {
    const baseModelURL = `${BASE_URL}model`;

    console.log("[initSessions] start, baseModelURL =", baseModelURL);
    setLoading({ text: "Loading models...", progress: null });

    // 主模型
    console.log("[initSessions] downloading net");
    const arrBufNet = await download(
      `${baseModelURL}/${modelName}`,
      ["Loading YOLOv8 Segmentation model", setLoading]
    );
    console.log("[initSessions] creating net session");
    const net = await InferenceSession.create(arrBufNet, { executionProviders: ["wasm"] });

    // NMS
    console.log("[initSessions] downloading nms");
    const arrBufNMS = await download(
      `${baseModelURL}/nms-yolov8.onnx`,
      ["Loading NMS model", setLoading]
    );
    console.log("[initSessions] creating nms session");
    const nms = await InferenceSession.create(arrBufNMS, { executionProviders: ["wasm"] });

    // Mask
    console.log("[initSessions] downloading mask");
    const arrBufMask = await download(
      `${baseModelURL}/mask-yolov8-seg.onnx`,
      ["Loading Mask model", setLoading]
    );
    console.log("[initSessions] creating mask session");
    const mask = await InferenceSession.create(arrBufMask, { executionProviders: ["wasm"] });

    // 预热
    setLoading({ text: "Warming up model...", progress: null });
    console.log("[initSessions] warmup");
    const tensor = new Tensor(
      "float32",
      new Float32Array(modelInputShape.reduce((a, b) => a * b)),
      modelInputShape
    );
    await net.run({ images: tensor });

    console.log("[initSessions] all sessions ready");
    return { net, nms, mask };
  })();

  return sessionsPromise;
}

// 顶层 init：先等 OpenCV，再初始化 ONNX sessions
async function initAll(setLoading, modelName, modelInputShape) {
  console.log("[initAll] begin");
  await waitForOpenCV();
  console.log("[initAll] OpenCV ready, init sessions...");
  const s = await initSessions(setLoading, modelName, modelInputShape);
  console.log("[initAll] sessions ready");
  return s;
}

const App = () => {
  const [session, setSession] = useState(null);
  const [loading, setLoading] = useState({ text: "Loading OpenCV.js", progress: null });
  const [image, setImage] = useState(null);

  const inputImage = useRef(null);
  const imageRef = useRef(null);
  const canvasRef = useRef(null);

  // 模型配置
  const modelName = "yolov8n-seg.onnx";
  const modelInputShape = [1, 3, 640, 640];
  const topk = 100;
  const iouThreshold = 0.45;
  const scoreThreshold = 0.25;

  useEffect(() => {
    let cancelled = false;

    (async () => {
      try {
        const s = await initAll(setLoading, modelName, modelInputShape);
        if (cancelled) return;
        setSession(s);
        window.__session = s;
        setLoading(null);
      } catch (e) {
        console.error("[App] Initialization error:", e);
        if (!cancelled) {
          setLoading({ text: `Initialization failed: ${e?.message || e}`, progress: null });
        }
      }
    })();

    return () => { cancelled = true; };
  }, []);

  return (
    <div className="App">
      {loading && (
        <Loader>
          {loading.progress != null
            ? `${loading.text} - ${loading.progress}%`
            : loading.text}
        </Loader>
      )}

      <div className="header">
        <h1>YOLOv8 Object Segmentation App</h1>
        <p>
          YOLOv8 object segmentation in browser powered by <code>onnxruntime-web</code>
        </p>
        <p>
          Serving : <code className="code">{modelName}</code>
        </p>
      </div>

      <div className="content">
        <img
          ref={imageRef}
          src={image ?? "#"}
          alt=""
          style={{ display: image ? "block" : "none" }}
          onLoad={() => {
            if (!session || !imageRef.current || !canvasRef.current) return;
            detectImage(
              imageRef.current,
              canvasRef.current,
              session,
              topk,
              iouThreshold,
              scoreThreshold,
              modelInputShape
            );
          }}
        />
        <canvas
          id="canvas"
          width={modelInputShape[2]}
          height={modelInputShape[3]}
          ref={canvasRef}
        />
      </div>

      <input
        type="file"
        ref={inputImage}
        accept="image/*"
        style={{ display: "none" }}
        onChange={(e) => {
          const file = e.target.files && e.target.files[0];
          if (!file) return;

          if (image) {
            URL.revokeObjectURL(image);
            setImage(null);
          }
          const url = URL.createObjectURL(file);
          if (imageRef.current) imageRef.current.src = url;
          setImage(url);
        }}
      />
      <div className="btn-container">
        <button onClick={() => inputImage.current && inputImage.current.click()}>
          Open local image
        </button>
        {image && (
          <button
            onClick={() => {
              if (imageRef.current) imageRef.current.src = "#";
              if (inputImage.current) inputImage.current.value = "";
              URL.revokeObjectURL(image);
              setImage(null);
            }}
          >
            Close image
          </button>
        )}
      </div>
    </div>
  );
};

export default App;