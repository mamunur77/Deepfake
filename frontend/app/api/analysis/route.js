import { Buffer } from "node:buffer";

const origin = new URL(process.env.GRADIO_URL || "http://127.0.0.1:7860").origin;
export const dynamic = "force-dynamic";
export const runtime = "nodejs";
const models = ["dinov2_vitb14", "dinov2_vits14", "deit_small_patch16_224", "efficientnet_b0", "sota_vit_detector (External pretrained baseline)"];

async function config() {
  const response = await fetch(origin + "/config", {cache:"no-store", signal:AbortSignal.timeout(8000)});
  if (!response.ok) throw new Error("The detector is unavailable.");
  return response.json();
}

export async function GET() {
  try { await config(); return Response.json({online:true}); }
  catch { return Response.json({online:false}, {status:503}); }
}

async function call(prefix, name, data) {
  const endpoint = origin + prefix + "/call/" + name;
  const request = await fetch(endpoint, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({data})});
  if (!request.ok) throw new Error("The detector rejected " + name + ".");
  const {event_id} = await request.json();
  const stream = await fetch(endpoint + "/" + encodeURIComponent(event_id), {cache:"no-store", signal:AbortSignal.timeout(300000)});
  for (const event of (await stream.text()).split(/\r?\n\r?\n/)) {
    if (event.startsWith("event: complete")) return JSON.parse(event.split(/\r?\ndata: /)[1]);
  }
  throw new Error("The detector could not complete " + name + ". Check the Python server log.");
}

async function evidence(prefix, file) {
  if (!file?.path) return null;
  const response = await fetch(origin + prefix + "/file=" + file.path.split("/").map(encodeURIComponent).join("/"));
  if (!response.ok) throw new Error("An evidence image could not be retrieved.");
  const mime = response.headers.get("content-type")?.split(";")[0];
  if (!["image/png","image/jpeg","image/webp"].includes(mime)) throw new Error("Unexpected evidence format.");
  return "data:" + mime + ";base64," + Buffer.from(await response.arrayBuffer()).toString("base64");
}

// The Python demo has one active model. Serialize selection and scoring for this local server.
let queue = Promise.resolve();
async function analyze(form) {
  const cfg = await config();
  const prefix = cfg.api_prefix || "";
  const model = form.get("model"), file = form.get("file"), mode = form.get("mode");
  if (!models.includes(model) || !file?.size || !["image","video"].includes(mode)) throw new Error("Choose a file and a supported model.");
  const threshold = Number(form.get("threshold")), margin = Number(form.get("margin")), frames = Number(form.get("frames"));
  if (!(threshold >= .05 && threshold <= .95 && margin >= 20 && margin <= 100 && Number.isInteger(frames) && frames >= 8 && frames <= 32)) throw new Error("Invalid analysis settings.");
  const upload = new FormData();
  upload.append("files", file, file.name);
  const uploaded = await fetch(origin + prefix + "/upload", {method:"POST", body:upload});
  if (!uploaded.ok) throw new Error("Upload failed.");
  const [path] = await uploaded.json();
  const media = {path, orig_name:file.name, meta:{_type:"gradio.FileData"}};
  const videoComponent = cfg.components.find(c => c.type === "video");
  const video = videoComponent?.api_info?.properties?.video ? {video:media, subtitles:null} : media;
  const [status] = await call(prefix,"on_model_change",[model]);
  const data = mode === "image"
    ? await call(prefix,"predict_single_image",[media,threshold,form.get("crop") === "true",margin])
    : await call(prefix,"predict_video",[video,frames,threshold]);
  const scores = data[1]?.confidences || [];
  return {status, summary:String(data[0]).replace(/<[^>]*>/g," ").replace(/\s+/g," ").trim(), scores,
    images:await Promise.all(data.slice(2).map(f => evidence(prefix,f)))};
}
export async function POST(request) {
  try {
    const form = await request.formData();
    const job = queue.then(() => analyze(form));
    queue = job.catch(() => {});
    return Response.json(await job);
  } catch (error) {
    return Response.json({error:error.message === "fetch failed" ? "Cannot reach the detector. Start the Python app on port 7860." : error.message}, {status:502});
  }
}
