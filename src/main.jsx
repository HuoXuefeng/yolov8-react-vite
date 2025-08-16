import React from "react";
import { createRoot } from "react-dom/client";
import * as ort from "onnxruntime-web";
import App from "./App";
import "./style/index.css";

const BASE = (import.meta.env.BASE_URL || "/").replace(/\/+$/, "/");

// 配置 ORT 环境（尽可能早）
ort.env.wasm.wasmPaths = `${BASE}ort-wasm/`; // 指向 public/ort-wasm
ort.env.wasm.numThreads = 1;                 // 禁用多线程（浏览器线程隔离/路径等问题更少）
ort.env.wasm.proxy = false;
ort.env.wasm.simd = true;

console.log("[ort cfg]", {
  wasmPaths: ort.env.wasm.wasmPaths,
  numThreads: ort.env.wasm.numThreads,
  proxy: ort.env.wasm.proxy,
  simd: ort.env.wasm.simd,
});

// 全局错误监听（可选）
window.addEventListener("error", (e) => console.log("[global error]", e.message));
window.addEventListener("unhandledrejection", (e) => console.log("[promise rejection]", e.reason));

// 渲染应用
createRoot(document.getElementById("root")).render(<App />);

// import React from "react";
// import { createRoot } from "react-dom/client";
// import * as ort from "onnxruntime-web";

// const BASE = (import.meta.env.BASE_URL || "/").replace(/\/+$/, "/");

// // 配置 ORT 环境（尽可能早）
// ort.env.wasm.wasmPaths = `${BASE}ort-wasm/`; // 指向 public/ort-wasm
// ort.env.wasm.numThreads = 1;                 // 禁用多线程
// ort.env.wasm.proxy = false;
// ort.env.wasm.simd = true;

// console.log("[ort cfg]", {
//   wasmPaths: ort.env.wasm.wasmPaths,
//   numThreads: ort.env.wasm.numThreads,
//   proxy: ort.env.wasm.proxy,
//   simd: ort.env.wasm.simd,
// });

// // 监听全局错误，便于诊断
// window.addEventListener("error", (e) => console.log("[global error]", e.message));
// window.addEventListener("unhandledrejection", (e) => console.log("[promise rejection]", e.reason));

// async function boot() {
//   console.log("[ort] init start");

//   // 不再预加载 jsep；让 ORT 自行按能力探测 import 你放在 /ort-wasm 下的 jsep.mjs

//   const so = { executionProviders: ["wasm"] };

//   // 用“存在的模型”触发初始化更直观；或者沿用不存在的都可以
//   try {
//     await ort.InferenceSession.create("/model/yolov8n-seg.onnx", so);
//   } catch (e) {
//     console.log("[expected model fetch error or init err]", e?.message || e);
//   }

//   try {
//     console.log("[ort] env", {
//       version: ort.version || "unknown",
//       build: ort.build || "unknown",
//       wasm: ort.env.wasm,
//     });
//   } catch {}

//   console.log("[ort] init done");
// }

// function App() {
//   return (
//     <div style={{ fontFamily: "system-ui, sans-serif", padding: 16 }}>
//       <h3>ORT Probe</h3>
//       <ol>
//         <li>Network：应看到 /ort-wasm/ort-wasm-simd-threaded.jsep.mjs?import 与 /ort-wasm/ort-wasm-simd-threaded.wasm。</li>
//         <li>Console：如果模型 OK，应看到 session 创建成功；若模型路径错误，也至少不应再出现 LinkError。</li>
//       </ol>
//     </div>
//   );
// }

// boot().catch((e) => console.error("[boot failed]", e));
// createRoot(document.getElementById("root")).render(<App />);