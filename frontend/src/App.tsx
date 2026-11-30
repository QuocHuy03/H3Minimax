import { useCallback, useEffect, useRef, useState } from "react";
import {
  Clapperboard,
  Download,
  ImagePlus,
  Loader2,
  AlertCircle,
  X,
} from "lucide-react";
import {
  getConfig,
  getJob,
  listJobs,
  submitJob,
  type Job,
  type ServerConfig,
} from "@/api";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

const FPS = 24;

const RESOLUTIONS: Record<string, { native: [number, number]; fast: [number, number] }> = {
  "16:9": { native: [1344, 768], fast: [960, 544] },
  "9:16": { native: [768, 1344], fast: [544, 960] },
  "1:1": { native: [768, 768], fast: [544, 544] },
  "4:3": { native: [1024, 768], fast: [736, 544] },
  "3:4": { native: [768, 1024], fast: [544, 736] },
};

// 17n+5 is the grid the video VAE decodes; 124 (5.17 s) and 362 (15.08 s) are
// the first and last values on it inside the model's 5-15 s window.
function snapFrames(frames: number): number {
  const clamped = Math.max(124, Math.min(362, Math.round(frames)));
  let n = Math.ceil((clamped - 5) / 17);
  let snapped = 17 * n + 5;
  while (snapped > 362) snapped = 17 * --n + 5;
  return snapped;
}

type Mode = "t2v" | "i2v";

export default function App() {
  const [cfg, setCfg] = useState<ServerConfig | null>(null);
  const [mode, setMode] = useState<Mode>("t2v");

  const [prompt, setPrompt] = useState("");
  const [seconds, setSeconds] = useState(5);
  // Seeded from the installed workflow once /api/config answers; 30 is only the
  // fallback for before that, and it matches the default profile. Hardcoding 8
  // meant the slider read one number while the graph sampled another.
  const [steps, setSteps] = useState(30);
  const [stepsTouched, setStepsTouched] = useState(false);
  // Draft first is the right default when a draft graph exists: it is the same
  // weights, so what you judge on the draft is what the final render keeps.
  const [draft, setDraft] = useState(false);
  const [aspect, setAspect] = useState<keyof typeof RESOLUTIONS>("16:9");
  // H3's native canvas is a 768 short edge, and the turbo LoRA is tuned for it.
  const [quality, setQuality] = useState<"native" | "fast">("native");
  const [seed, setSeed] = useState<string>("");
  const [firstFrame, setFirstFrame] = useState<File | null>(null);
  const [lastFrame, setLastFrame] = useState<File | null>(null);
  // Preprocessed control frames and the join this clip leads into. Both are
  // backend capabilities that stay unreachable without a control here.
  const [controlFrame, setControlFrame] = useState<File | null>(null);
  const [transitionOut, setTransitionOut] = useState<string>("");

  const [jobs, setJobs] = useState<Job[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    getConfig()
      .then((c) => {
        setCfg(c);
        // Don't clobber a number the user has already moved.
        if (typeof c.steps === "number" && !stepsTouched) setSteps(c.steps);
        if (c.has_draft) setDraft(true);
      })
      .catch(() => setError("Cannot reach the backend on :8000."));
    refreshJobs();
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      setJobs(await listJobs());
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    if (!activeId) return;
    const tick = async () => {
      try {
        const j = await getJob(activeId);
        setJobs((prev) => {
          const rest = prev.filter((p) => p.id !== j.id);
          return [j, ...rest].sort((a, b) => b.created_at - a.created_at);
        });
        if (j.status === "done" || j.status === "error") {
          if (pollRef.current) window.clearInterval(pollRef.current);
          pollRef.current = null;
        }
      } catch {
        /* ignore */
      }
    };
    tick();
    pollRef.current = window.setInterval(tick, 1500);
    return () => {
      if (pollRef.current) window.clearInterval(pollRef.current);
    };
  }, [activeId]);

  const frames = snapFrames(seconds * FPS);
  const realSeconds = (frames / FPS).toFixed(1);
  const [w, h] = RESOLUTIONS[aspect][quality];

  async function onSubmit(override?: { seed?: number; draft?: boolean }) {
    setError(null);
    if (!prompt.trim()) {
      setError("Enter a prompt first.");
      return;
    }
    if (mode === "i2v" && !firstFrame && !lastFrame) {
      setError("Image-to-Video needs a first and/or last frame.");
      return;
    }
    setBusy(true);
    try {
      const job = await submitJob({
        mode,
        prompt,
        num_frames: frames,
        num_inference_steps: steps,
        seed:
          override?.seed !== undefined
            ? override.seed
            : seed.trim() === ""
              ? null
              : Number(seed),
        width: w,
        height: h,
        image: mode === "i2v" ? firstFrame : null,
        last_image: mode === "i2v" ? lastFrame : null,
        // Control frames steer motion in t2v as well, so they are not gated on mode.
        control_image: controlFrame,
        transition_out: transitionOut || null,
        draft: override?.draft !== undefined ? override.draft : draft,
      });
      setActiveId(job.id);
      setJobs((prev) => [job, ...prev]);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const active = jobs.find((j) => j.id === activeId) ?? jobs[0] ?? null;

  return (
    <div className="min-h-screen bg-background">
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 lg:py-8">
        {/* Header */}
        <header className="mb-6 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-primary">
              <Clapperboard className="h-5 w-5 text-primary-foreground" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight">MiniMax-H3 Video Studio</h1>
              <p className="text-sm text-muted-foreground">
                Open-weight text / image to video with native audio
              </p>
            </div>
          </div>
          {cfg && <StatusBadge cfg={cfg} />}
        </header>

        <div className="grid gap-5 lg:grid-cols-2">
          {/* Controls */}
          <Card>
            <CardContent className="space-y-5 p-5">
              <Tabs value={mode} onValueChange={(v) => setMode(v as Mode)}>
                <TabsList className="grid w-full grid-cols-2">
                  <TabsTrigger value="t2v">Text to Video</TabsTrigger>
                  <TabsTrigger value="i2v">Image to Video</TabsTrigger>
                </TabsList>
              </Tabs>

              <div className="space-y-2">
                <Label htmlFor="prompt">Prompt</Label>
                <Textarea
                  id="prompt"
                  rows={4}
                  value={prompt}
                  placeholder="A red fox trotting through a snowy pine forest, snow crunching underfoot"
                  onChange={(e) => setPrompt(e.target.value)}
                />
              </div>

              {mode === "i2v" && (
                <div className="grid grid-cols-2 gap-4">
                  <ImageField label="First frame" file={firstFrame} onChange={setFirstFrame} />
                  <ImageField label="Last frame (optional)" file={lastFrame} onChange={setLastFrame} />
                </div>
              )}

              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <ImageField
                    label="Control frames (optional)"
                    file={controlFrame}
                    onChange={setControlFrame}
                  />
                  <p className="text-xs text-muted-foreground">
                    A pose skeleton, depth map or edge map &mdash; not raw footage.
                    Steers the motion instead of describing it. Needs a graph built
                    with <code>--control</code>.
                  </p>
                </div>

                {cfg?.transitions && cfg.transitions.length > 0 && (
                  <div className="space-y-2">
                    <Label>Ends on</Label>
                    <Select
                      value={transitionOut || "none"}
                      onValueChange={(v) => setTransitionOut(v === "none" ? "" : v)}
                    >
                      <SelectTrigger>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="none">Nothing in particular</SelectItem>
                        {cfg.transitions.map((t) => (
                          <SelectItem key={t.key} value={t.key}>
                            {t.label}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                    <p className="text-xs text-muted-foreground">
                      {cfg.transitions.find((t) => t.key === transitionOut)?.note ??
                        "How this clip should end, so the next one can continue through it."}
                    </p>
                  </div>
                )}
              </div>

              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Label>Duration</Label>
                  <span className="text-sm text-muted-foreground">
                    <span className="font-medium text-foreground">{realSeconds}s</span> · {frames} frames @ {FPS}fps
                  </span>
                </div>
                <Slider
                  min={5}
                  max={15}
                  step={1}
                  value={[seconds]}
                  onValueChange={(v) => setSeconds(v[0])}
                />
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <Label>Aspect ratio</Label>
                  <Select value={aspect} onValueChange={(v) => setAspect(v as keyof typeof RESOLUTIONS)}>
                    <SelectTrigger>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {Object.keys(RESOLUTIONS).map((a) => (
                        <SelectItem key={a} value={a}>{a}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                <div className="space-y-2">
                  <Label>Quality</Label>
                  <Select value={quality} onValueChange={(v) => setQuality(v as "native" | "fast")}>
                    <SelectTrigger>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="fast">Draft · 544 short edge</SelectItem>
                      <SelectItem value="native">Native · 768 short edge</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>
              <p className="text-xs text-muted-foreground">
                Canvas {w} x {h} px ({((w * h) / 1e6).toFixed(2)} MP)
              </p>
              {/* The saving is smaller than it looks and the cost lands on
                  faces. Measured: a 544 short edge runs at roughly 0.40-0.55x
                  the time, not the ~2.3x-per-step figure that gets repeated.
                  And at 864x480 one tester got clean faces on a close-up and
                  unusable ones on a wide shot of the same scene -- what matters
                  is how many pixels the face gets, not the frame. Upscaling
                  afterwards did not recover them. */}
              {quality === "fast" && (
                <p className="text-xs text-amber-600 dark:text-amber-500">
                  Saves roughly half the time, but faces suffer below ~1 MP on
                  anything wider than a close-up, and upscaling does not bring
                  them back. For a wide shot, reframe closer rather than drop
                  resolution.
                </p>
              )}

              {cfg?.has_draft && (
                <div className="space-y-2">
                  <Label>Pass</Label>
                  <Select
                    value={draft ? "draft" : "final"}
                    onValueChange={(v) => {
                      const isDraft = v === "draft";
                      setDraft(isDraft);
                      // Keep the step count honest: the two graphs sample
                      // different amounts, and the UI patches steps per job.
                      const n = isDraft ? cfg?.draft_steps : cfg?.steps;
                      if (typeof n === "number") setSteps(n);
                    }}
                  >
                    <SelectTrigger>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="draft">
                        Draft - turbo LoRA, {cfg.draft_steps ?? 8} steps
                      </SelectItem>
                      <SelectItem value="final">
                        Final - base model, {cfg.steps ?? 30} steps
                      </SelectItem>
                    </SelectContent>
                  </Select>
                  <p className="text-xs text-muted-foreground">
                    Same weights either way, so a draft shows you the real framing and
                    motion. Find a seed on drafts, then render it final.
                  </p>
                </div>
              )}

              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <Label>Steps</Label>
                    <span className="text-sm font-medium">{steps}</span>
                  </div>
                  <Slider
                    min={4}
                    max={60}
                    step={1}
                    value={[steps]}
                    onValueChange={(v) => {
                      setStepsTouched(true);
                      setSteps(v[0]);
                    }}
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="seed">Seed</Label>
                  <Input
                    id="seed"
                    type="number"
                    value={seed}
                    placeholder="Random"
                    onChange={(e) => setSeed(e.target.value)}
                  />
                </div>
              </div>

              {error && (
                <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm text-destructive">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{error}</span>
                </div>
              )}

              {/* The graph names weights this ComfyUI does not have. Saying so
                  here costs one glance; finding out at render time costs a
                  written prompt and the wait. */}
              {cfg?.missing_files && cfg.missing_files.length > 0 && (
                <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm text-destructive">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div className="space-y-1">
                    <p className="font-medium">
                      The installed workflow asks for {cfg.missing_files.length} file
                      {cfg.missing_files.length > 1 ? "s" : ""} this ComfyUI does not have.
                    </p>
                    <ul className="space-y-0.5 font-mono text-xs">
                      {cfg.missing_files.map((m) => (
                        <li key={`${m.node}.${m.field}`}>
                          {m.class_type}: {m.wanted}
                        </li>
                      ))}
                    </ul>
                    <p className="text-xs">
                      Rebuild for the profile that is installed:{" "}
                      <code>python -m app.tpl2api --profile &lt;name&gt;</code>
                    </p>
                  </div>
                </div>
              )}

              <Button className="w-full" disabled={busy} onClick={() => void onSubmit()}>
                {busy && <Loader2 className="animate-spin" />}
                {busy ? "Submitting" : cfg?.has_draft && draft ? "Generate draft" : "Generate"}
              </Button>
              <p className="text-xs text-muted-foreground">
                No negative prompt or guidance scale — MiniMax-H3 is guidance-distilled. Output carries native stereo audio.
              </p>
            </CardContent>
          </Card>

          {/* Result + history */}
          <div className="space-y-5">
            <Card>
              <CardHeader className="p-5 pb-0">
                <CardTitle>Result</CardTitle>
              </CardHeader>
              <CardContent className="p-5">
                <Preview
                  job={active}
                  onRenderFinal={(s) => {
                    setSeed(String(s));
                    setDraft(false);
                    if (typeof cfg?.steps === "number") setSteps(cfg.steps);
                    void onSubmit({ seed: s, draft: false });
                  }}
                />
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="p-5 pb-0">
                <CardTitle>History</CardTitle>
              </CardHeader>
              <CardContent className="p-5">
                {jobs.length === 0 ? (
                  <p className="text-sm text-muted-foreground">No jobs yet.</p>
                ) : (
                  <div className="space-y-2">
                    {jobs.map((j) => (
                      <button
                        key={j.id}
                        onClick={() => setActiveId(j.id)}
                        className={`flex w-full items-center gap-3 rounded-md border px-3 py-2 text-left transition-colors hover:bg-accent ${
                          j.id === active?.id ? "border-primary" : "border-border"
                        }`}
                      >
                        <StatusDot status={j.status} />
                        <span className="w-10 shrink-0 text-xs font-semibold uppercase text-primary">
                          {j.mode}
                        </span>
                        <span className="flex-1 truncate text-sm text-muted-foreground">
                          {String(j.params.prompt ?? "")}
                        </span>
                        <span className="shrink-0 text-xs text-muted-foreground">{j.status}</span>
                      </button>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
}

function StatusBadge({ cfg }: { cfg: ServerConfig }) {
  if (cfg.backend === "comfy") {
    return cfg.comfy_online ? (
      <Badge variant="success">ComfyUI · connected</Badge>
    ) : (
      <Badge variant="warning">ComfyUI · offline</Badge>
    );
  }
  if (cfg.mock) return <Badge variant="warning">Mock mode</Badge>;
  return <Badge variant="success">Live · {cfg.device_mode}</Badge>;
}

function ImageField({
  label,
  file,
  onChange,
}: {
  label: string;
  file: File | null;
  onChange: (f: File | null) => void;
}) {
  const url = file ? URL.createObjectURL(file) : null;
  return (
    <div className="space-y-2">
      <Label>{label}</Label>
      <label className="relative flex h-28 cursor-pointer items-center justify-center overflow-hidden rounded-md border border-dashed border-input bg-background transition-colors hover:bg-accent">
        {url ? (
          <img src={url} alt={label} className="h-full w-full object-cover" />
        ) : (
          <span className="flex flex-col items-center gap-1 text-xs text-muted-foreground">
            <ImagePlus className="h-5 w-5" />
            Upload
          </span>
        )}
        <input
          type="file"
          accept="image/png,image/jpeg,image/webp"
          className="absolute inset-0 cursor-pointer opacity-0"
          onChange={(e) => onChange(e.target.files?.[0] ?? null)}
        />
      </label>
      {file && (
        <button
          type="button"
          onClick={() => onChange(null)}
          className="flex items-center gap-1 text-xs text-destructive hover:underline"
        >
          <X className="h-3 w-3" /> Remove
        </button>
      )}
    </div>
  );
}

function StatusDot({ status }: { status: Job["status"] }) {
  const color =
    status === "done"
      ? "bg-emerald-500"
      : status === "error"
        ? "bg-destructive"
        : status === "running"
          ? "bg-amber-500 animate-pulse"
          : "bg-muted-foreground";
  return <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${color}`} />;
}

function Preview({
  job,
  onRenderFinal,
}: {
  job: Job | null;
  onRenderFinal?: (seed: number) => void;
}) {
  if (!job) {
    return (
      <div className="flex min-h-56 items-center justify-center rounded-md border border-dashed bg-muted/30 text-sm text-muted-foreground">
        Your video will appear here.
      </div>
    );
  }

  if (job.status === "done" && job.video_url) {
    return (
      <div className="space-y-3">
        <video
          src={job.video_url}
          controls
          autoPlay
          loop
          playsInline
          className="w-full rounded-md bg-black"
        />
        {typeof job.params?.seed === "number" && (
          <p className="text-xs text-muted-foreground">
            Seed <span className="font-mono">{job.params.seed}</span>
            {job.params?.draft ? " - draft pass" : ""}
          </p>
        )}
        {/* The whole point of the draft pass: keep this noise, spend the steps. */}
        {job.params?.draft === true && typeof job.params?.seed === "number" && onRenderFinal && (
          <Button className="w-full" onClick={() => onRenderFinal(job.params.seed as number)}>
            Render final at this seed
          </Button>
        )}
        <Button asChild variant="secondary" className="w-full">
          <a href={job.video_url} download>
            <Download /> Download mp4
          </a>
        </Button>
      </div>
    );
  }

  if (job.status === "error") {
    return (
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm font-medium text-destructive">
          <AlertCircle className="h-4 w-4" /> Generation failed
        </div>
        <LogView logs={job.logs} />
      </div>
    );
  }

  return (
    <div className="flex min-h-56 flex-col items-center justify-center gap-3 rounded-md border border-dashed bg-muted/30">
      <Loader2 className="h-7 w-7 animate-spin text-primary" />
      <p className="text-sm text-muted-foreground">
        {job.status === "queued" ? "Queued" : "Rendering"}
      </p>
      <div className="w-full px-4">
        <LogView logs={job.logs} />
      </div>
    </div>
  );
}

function LogView({ logs }: { logs: string[] }) {
  if (!logs?.length) return null;
  return (
    <pre className="max-h-44 overflow-auto whitespace-pre-wrap break-words rounded-md border bg-muted/50 p-3 text-xs text-muted-foreground">
      {logs.slice(-12).join("\n")}
    </pre>
  );
}
