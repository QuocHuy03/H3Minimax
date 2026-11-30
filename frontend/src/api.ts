// Thin API client for the FastAPI backend.

export interface ServerConfig {
  backend: "comfy" | "diffusers";
  mock: boolean;
  fps: number;
  min_frames: number;
  max_frames: number;
  // comfy backend
  comfy_url?: string;
  comfy_online?: boolean;
  /** Step count baked into the installed workflow, so the slider shows the
   *  number that will actually be sampled rather than a hardcoded guess. */
  steps?: number | null;
  /** Whether a fast draft graph was built, and what it samples. */
  has_draft?: boolean;
  draft_steps?: number | null;
  /** Loaders in the installed graph naming a file this ComfyUI does not have.
   *  Non-empty means the workflow and the GPU's weights disagree. */
  missing_files?: MissingFile[];
  missing_files_error?: string;
  /** Join vocabulary served by the backend, so the UI never invents a name the
   *  graph does not know. See backend/app/chain.py. */
  transitions?: Transition[];
  default_transition?: string;
  // diffusers backend
  model_id?: string;
  device_mode?: string;
  device?: string;
}

export interface Transition {
  key: string;
  label: string;
  /** Why this join survives a shared frame; shown as help text. */
  note: string;
}

export interface MissingFile {
  node: string;
  class_type: string;
  field: string;
  wanted: string;
  available: string;
}

export type JobStatus = "queued" | "running" | "done" | "error";

export interface Job {
  id: string;
  mode: "t2v" | "i2v";
  status: JobStatus;
  params: Record<string, unknown>;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  logs: string[];
  error: string | null;
  output_file: string | null;
  video_url: string | null;
  /** Set by qc.py when the finished mp4 looks wrong (17-frame flicker, or a
   *  near-black clip). Null on a clean render. */
  quality_warning?: string | null;
}

export interface GenerateInput {
  mode: "t2v" | "i2v";
  prompt: string;
  num_frames: number;
  num_inference_steps: number;
  seed?: number | null;
  width?: number | null;
  height?: number | null;
  image?: File | null;
  last_image?: File | null;
  /** Render through the fast draft graph: same weights, turbo LoRA patched in. */
  draft?: boolean;
  /** Preprocessed control frames (pose skeleton, depth or edge map) for the Fun
   *  ControlNet. Not raw footage, and only used if the installed graph was
   *  built with --control. */
  control_image?: File | null;
  /** Continue a finished job: its last frame becomes this clip's first frame. */
  continue_from?: string | null;
  /** The join this clip comes out of, and the one it leads into. */
  transition_in?: string | null;
  transition_out?: string | null;
}

export async function getConfig(): Promise<ServerConfig> {
  const r = await fetch("/api/config");
  if (!r.ok) throw new Error("config failed");
  return r.json();
}

export async function submitJob(input: GenerateInput): Promise<Job> {
  const fd = new FormData();
  fd.set("mode", input.mode);
  fd.set("prompt", input.prompt);
  fd.set("num_frames", String(input.num_frames));
  fd.set("num_inference_steps", String(input.num_inference_steps));
  if (input.seed != null && input.seed !== undefined) fd.set("seed", String(input.seed));
  if (input.width) fd.set("width", String(input.width));
  if (input.height) fd.set("height", String(input.height));
  if (input.image) fd.set("image", input.image);
  if (input.last_image) fd.set("last_image", input.last_image);
  if (input.draft) fd.set("draft", "true");
  if (input.control_image) fd.set("control_image", input.control_image);
  if (input.continue_from) fd.set("continue_from", input.continue_from);
  if (input.transition_in) fd.set("transition_in", input.transition_in);
  if (input.transition_out) fd.set("transition_out", input.transition_out);

  const r = await fetch("/api/generate", { method: "POST", body: fd });
  if (!r.ok) {
    const txt = await r.text();
    throw new Error(txt || `generate failed (${r.status})`);
  }
  return r.json();
}

export async function getJob(id: string): Promise<Job> {
  const r = await fetch(`/api/jobs/${id}`);
  if (!r.ok) throw new Error("job fetch failed");
  return r.json();
}

export async function listJobs(): Promise<Job[]> {
  const r = await fetch("/api/jobs");
  if (!r.ok) throw new Error("jobs fetch failed");
  return (await r.json()).jobs;
}
