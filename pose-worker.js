/* A classic worker allows the MediaPipe WASM loader to use importScripts. */
let landmarker;

/** 用处理器模拟的“显卡”（没有真显卡时浏览器会给这个）比直接用 CPU 慢得多，不用。 */
const SOFTWARE_RENDERER = /swiftshader|llvmpipe|softpipe|software|basic render/i;

const local = path => new URL(path, self.location.href).href;

/** 显卡识别用的画布，以及显卡名字。没有显卡加速、或只是软件模拟时抛出错误，页面随后改用 CPU。 */
function gpuCanvas() {
  if (typeof OffscreenCanvas === "undefined") throw new Error("GPU: no OffscreenCanvas");
  const probe = new OffscreenCanvas(1, 1).getContext("webgl2");
  if (!probe) throw new Error("GPU: no WebGL 2");
  const info = probe.getExtension("WEBGL_debug_renderer_info");
  const renderer = String(probe.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : probe.RENDERER));
  probe.getExtension("WEBGL_lose_context")?.loseContext();
  if (SOFTWARE_RENDERER.test(renderer)) throw new Error("GPU: software renderer " + renderer);
  const canvas = new OffscreenCanvas(1, 1);
  // 练习中显卡被收回（睡眠唤醒、显卡切换、驱动重启）：告诉页面改用 CPU。
  canvas.addEventListener("webglcontextlost", () => self.postMessage({ type: "error", message: "GPU: context lost" }));
  return { canvas, renderer };
}

/**
 * 显卡自检：正式识别前先用显卡识别一张自带的人像。识别不了就在这里出错；识别结果随 ready 送回页面，
 * 由页面和事先用 CPU 算好的结果对照（src/recognition.ts 的 gpuProblem），不符合就改用 CPU。
 * 显卡第一次识别要编译程序，比较慢，也在这里提前做完。
 */
async function recognizeCheckImage() {
  const image = await createImageBitmap(new Blob([await download(local("./gpu-check/person.jpg"))], { type: "image/jpeg" }));
  try {
    const { landmarks } = landmarker.detect(image);
    return { landmarks, width: image.width, height: image.height };
  } finally {
    image.close();
  }
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + " HTTP " + response.status);
  return response.arrayBuffer();
}

/** 下载识别程序和模型。单独做这一步，页面才能分清是网络慢或下载失败，还是显卡用不了（只有后一种才改用 CPU）。 */
async function downloadFiles(model) {
  try {
    const { FilesetResolver, PoseLandmarker } = await import("./vision/vision_bundle.mjs");
    const files = await FilesetResolver.forVisionTasks(local("./vision/wasm"));
    // 识别程序由 MediaPipe 自己再读一次，这时已经在浏览器缓存里。
    const [bytes] = await Promise.all([
      download(local("./models/" + model)), download(files.wasmLoaderPath), download(files.wasmBinaryPath),
    ]);
    return { PoseLandmarker, files, bytes: new Uint8Array(bytes) };
  } catch (error) {
    error.download = true;
    throw error;
  }
}

async function initialize(model, delegate) {
  const { PoseLandmarker, files, bytes } = await downloadFiles(model);
  self.postMessage({ type: "downloaded" });
  const gpu = delegate === "GPU" ? gpuCanvas() : null;
  landmarker = await PoseLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetBuffer: bytes, delegate },
    ...(gpu ? { canvas: gpu.canvas } : {}),
    // Re-detect each sampled video frame so a previous position cannot persist as a second person.
    runningMode: "IMAGE",
    numPoses: 2,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
  });
  self.postMessage(gpu
    ? { type: "ready", delegate, renderer: gpu.renderer, check: await recognizeCheckImage() }
    : { type: "ready", delegate });
}

function detect({ image, id }) {
  try {
    const { landmarks, worldLandmarks } = landmarker.detect(image);
    self.postMessage({ type: "result", id, landmarks, worldLandmarks });
  } finally {
    image.close();
  }
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      // Only the bundled Pose Landmarker files in ./models/ (see src/model.ts).
      if (!/^pose_landmarker_(lite|full|heavy)\.task$/.test(data.model)) throw new Error("unknown model " + data.model);
      await initialize(data.model, data.delegate === "GPU" ? "GPU" : "CPU");
    }
    if (data.type === "frame") detect(data);
  } catch (error) {
    self.postMessage({ type: "error", message: String(error), download: !!error?.download });
  }
};
