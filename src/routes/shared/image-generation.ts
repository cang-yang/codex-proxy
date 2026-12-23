/**
 * Images API 与 Codex Responses image_generation 工具之间的转换。
 *
 * 这里不负责账号领取、重试或响应写回；这些生命周期统一由 proxy-handler
 * 负责，避免 Images 兼容层复制一套上游编排。
 */

import { z } from "zod";
import type { UpstreamAdapter } from "../../proxy/upstream-adapter.js";
import type { CodexResponsesRequest } from "../../proxy/codex-api.js";
import type { UsageInfo } from "../../translation/codex-event-extractor.js";
import { extractCodexError, parseCodexEvent } from "../../types/codex-events.js";
import { ImageFailure, isImagePolicyError, type ImagePhase } from "./image-failure.js";
import { codexApiErrorFromEvent } from "../../translation/codex-api-error-from-event.js";
import type {
  FormatCollectTranslatorResult,
  ResponseMetadata,
} from "./proxy-handler-types.js";

const IMAGE_SIZES = [
  "1024x1024",
  "1024x1536",
  "1536x1024",
  "2048x2048",
  "2048x3072",
  "3072x2048",
  "3840x2160",
  "2160x3840",
  "2304x3072",
  "auto",
] as const;

const IMAGE_OUTPUT_FORMATS = ["png", "jpeg", "webp"] as const;
const IMAGE_BACKGROUNDS = ["auto", "opaque"] as const;
const IMAGE_MODERATION_LEVELS = ["auto", "low"] as const;

const ImageResponseFormatSchema = z.union([
  z.literal("b64_json"),
  z.object({ type: z.literal("b64_json") }),
]);

/** Images generations 的最小兼容请求。未知字段保留在解析结果中但不会转发。 */
export const ImageGenerationRequestSchema = z.object({
  model: z.string().trim().min(1),
  prompt: z.string().trim().min(1).max(32768),
  size: z.enum(IMAGE_SIZES).optional(),
  quality: z.enum(["standard", "hd"]).optional(),
  output_format: z.enum(IMAGE_OUTPUT_FORMATS).optional(),
  output_compression: z.number().int().min(0).max(100).optional(),
  background: z.enum(IMAGE_BACKGROUNDS).optional(),
  moderation: z.enum(IMAGE_MODERATION_LEVELS).optional(),
  partial_images: z.number().int().min(0).max(3).optional(),
  n: z.literal(1).optional(),
  response_format: ImageResponseFormatSchema.optional(),
  /** Images generations 本身只返回完整 JSON，不提供 SSE。 */
  stream: z.literal(false).optional(),
}).passthrough();

export type ImageGenerationRequest = z.infer<typeof ImageGenerationRequestSchema>;

/**
 * Images edits 的最小兼容请求（Codex JSON 协议：`images[]` 携带 data:/https
 * 引用，见 Codex CLI codex-api endpoint/images.rs 的 ImageEditRequest）。
 * 未知字段保留在解析结果中但不会转发。
 */
export const ImageEditRequestSchema = z.object({
  model: z.string().trim().min(1),
  prompt: z.string().trim().min(1).max(32768),
  images: z.array(
    z.object({
      image_url: z.string().trim().min(1).refine(
        (url) => url.startsWith("data:") || url.startsWith("http://") || url.startsWith("https://"),
        { message: "image_url must be a data: or http(s) URL" },
      ),
    }),
  ).min(1).max(16),
  size: z.enum(IMAGE_SIZES).optional(),
  quality: z.string().trim().min(1).optional(),
  background: z.enum(IMAGE_BACKGROUNDS).optional(),
  output_format: z.enum(IMAGE_OUTPUT_FORMATS).optional(),
  output_compression: z.number().int().min(0).max(100).optional(),
  moderation: z.enum(IMAGE_MODERATION_LEVELS).optional(),
  partial_images: z.number().int().min(0).max(3).optional(),
  n: z.literal(1).optional(),
  mask: z.never().optional(),
  response_format: z.literal("b64_json").optional(),
}).passthrough();

export type ImageEditRequest = z.infer<typeof ImageEditRequestSchema>;

/**
 * multipart edits 转换结果：转换后的 Codex JSON 协议体，或面向客户端的错误消息。
 */
export type MultipartEditsConversion =
  | { ok: true; body: Record<string, unknown> }
  | { ok: false; error: string };

/**
 * 将 OpenAI Images edits 的 multipart/form-data 转换为 Codex JSON edits 协议体
 * （`images[]` 携带 data: URL），随后可走 API-key 透传或账号模式 Edit mode 转换。
 *
 * 仅接受标准字段；`mask` 上游后端不支持，显式拒绝以免客户端误以为蒙版生效；
 * `response_format` 仅接受 `b64_json`（本端点恒返回 b64）。文件整缓冲 + base64
 * 编码由调用方的运行时内存约束兜底。
 */
export async function convertMultipartEditsBody(form: FormData): Promise<MultipartEditsConversion> {
  const files = [...form.getAll("image[]"), ...form.getAll("image")]
    .filter((v): v is File => v instanceof File);
  if (files.length === 0) return { ok: false, error: "image file is required" };
  if (files.length > 16) return { ok: false, error: "at most 16 image files are supported" };

  if ([...form.getAll("mask")].some((v) => v instanceof File)) {
    return { ok: false, error: "mask is not supported by the Codex image editing backend" };
  }

  const responseFormat = form.get("response_format");
  if (typeof responseFormat === "string" && responseFormat.trim() && responseFormat.trim() !== "b64_json") {
    return { ok: false, error: "only response_format=b64_json is supported" };
  }

  const prompt = form.get("prompt");
  if (typeof prompt !== "string" || !prompt.trim()) return { ok: false, error: "prompt is required" };
  const model = form.get("model");
  if (typeof model !== "string" || !model.trim()) return { ok: false, error: "model is required" };

  const scalar = (name: string): string | undefined => {
    const value = form.get(name);
    return typeof value === "string" && value.trim() ? value.trim() : undefined;
  };
  const numeric = (name: string): number | undefined => {
    const value = scalar(name);
    if (value === undefined) return undefined;
    const parsed = Number(value);
    // NaN 保持可序列化判定失败：Number.isFinite 检查后原样传给 schema 拒绝。
    return Number.isNaN(parsed) ? Number.NaN : parsed;
  };

  const body: Record<string, unknown> = {
    model: model.trim(),
    prompt: prompt.trim(),
    images: await Promise.all(files.map(async (file) => ({
      image_url: `data:${file.type || "image/png"};base64,${Buffer.from(await file.arrayBuffer()).toString("base64")}`,
    }))),
  };
  const size = scalar("size");
  if (size) body.size = size;
  const quality = scalar("quality");
  if (quality) body.quality = quality;
  const background = scalar("background");
  if (background) body.background = background;
  const outputFormat = scalar("output_format");
  if (outputFormat) body.output_format = outputFormat;
  const outputCompression = numeric("output_compression");
  if (outputCompression !== undefined) body.output_compression = outputCompression;
  const moderation = scalar("moderation");
  if (moderation) body.moderation = moderation;
  const partialImages = numeric("partial_images");
  if (partialImages !== undefined) body.partial_images = partialImages;
  const n = numeric("n");
  if (n !== undefined) body.n = n;

  return { ok: true, body };
}

/**
 * Images 共用校验：PNG 输出只允许 100 压缩（Codex image_generation 工具约束）。
 * 违规时返回错误消息文本，合法时返回 null。
 */
export function validateImagePngCompression(
  outputFormat: "png" | "jpeg" | "webp" | undefined,
  outputCompression: number | undefined,
): string | null {
  if ((outputFormat ?? "png") === "png" && outputCompression !== undefined && outputCompression !== 100) {
    return "output_compression must be 100 when output_format is png";
  }
  return null;
}

/**
 * 将 Images 请求转换为 Codex Responses 请求。
 * `hostModel` 必须来自显式服务端配置；客户端传入的 gpt-image-2 只是
 * Images API 的模型标识，不能作为 Codex 宿主聊天模型发送。
 */
export function buildImageGenerationCodexRequest(
  request: ImageGenerationRequest,
  hostModel: string,
): CodexResponsesRequest {
  const imageTool: Record<string, unknown> = {
    type: "image_generation",
    size: request.size ?? "auto",
    output_format: request.output_format ?? "png",
  };
  if (request.output_compression !== undefined) {
    imageTool.output_compression = request.output_compression;
  }
  if (request.background !== undefined) imageTool.background = request.background;
  if (request.moderation !== undefined) imageTool.moderation = request.moderation;
  if (request.partial_images !== undefined) imageTool.partial_images = request.partial_images;

  return {
    model: hostModel,
    instructions: "",
    input: [{
      role: "user",
      content: [{ type: "input_text", text: request.prompt }],
    }],
    stream: true,
    store: false,
    tools: [imageTool],
    ...(process.env.CODEX_PROXY_DISABLE_WS !== "1" ? { useWebSocket: true } : {}),
  };
}

/**
 * 将 Images edits 请求转换为 Codex Responses 请求（Edit mode）：参考图以
 * `input_image` 内容块进入 user 消息（data: 与 https URL 均可），由
 * image_generation 工具执行编辑。`hostModel` 语义同 buildImageGenerationCodexRequest。
 */
export function buildImageEditCodexRequest(
  request: ImageEditRequest,
  hostModel: string,
): CodexResponsesRequest {
  const imageTool: Record<string, unknown> = {
    type: "image_generation",
    size: request.size ?? "auto",
    output_format: request.output_format ?? "png",
  };
  if (request.output_compression !== undefined) {
    imageTool.output_compression = request.output_compression;
  }
  if (request.background !== undefined) imageTool.background = request.background;
  if (request.moderation !== undefined) imageTool.moderation = request.moderation;
  if (request.partial_images !== undefined) imageTool.partial_images = request.partial_images;
  if (request.quality !== undefined) imageTool.quality = request.quality;

  return {
    model: hostModel,
    instructions: "",
    input: [{
      role: "user",
      content: [
        { type: "input_text", text: request.prompt },
        ...request.images.map((image) => ({
          type: "input_image" as const,
          image_url: image.image_url,
        })),
      ],
    }],
    stream: true,
    store: false,
    tools: [imageTool],
    ...(process.env.CODEX_PROXY_DISABLE_WS !== "1" ? { useWebSocket: true } : {}),
  };
}

interface ImageGenerationCall {
  result: string;
  revised_prompt?: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseImageGenerationCall(value: unknown): ImageGenerationCall | null {
  if (!isRecord(value) || value.type !== "image_generation_call") return null;
  if (typeof value.result !== "string" || value.result.length === 0) return null;
  return {
    result: value.result,
    ...(typeof value.revised_prompt === "string" ? { revised_prompt: value.revised_prompt } : {}),
  };
}

/**
 * 收集 Responses SSE 中的最终图片结果并包装成标准 Images JSON。
 * partial_image 事件刻意不向客户端单独暴露：Images generations 是非流式接口，
 * 但请求参数仍会透传给上游，让上游按客户端意图生成完整结果。
 */
export async function collectImageGenerationResponse(options: {
  api: UpstreamAdapter;
  response: Response;
  onResponseMetadata?: (metadata: ResponseMetadata) => void;
}): Promise<FormatCollectTranslatorResult> {
  let responseId: string | null = null;
  let usage: UsageInfo = { input_tokens: 0, output_tokens: 0 };
  let image: ImageGenerationCall | null = null;
  let phase: ImagePhase = "waiting";
  let completed = false;
  let text = false;
  let refused = false;
  let toolFailed = false;
  let imageId: string | undefined;

  function inspectPart(part: unknown) {
    if (!isRecord(part)) return;
    if (part.type === "refusal") refused = true;
    if (part.type === "output_text" && part.text) text = true;
  }

  function inspectItem(item: unknown) {
    if (!isRecord(item)) return;
    inspectPart(item);
    if (Array.isArray(item.content)) item.content.forEach(inspectPart);
    if (item.type !== "image_generation_call") return;
    if (item.error && isImagePolicyError(extractCodexError(item))) throw new ImageFailure("filtered", phase);
    if (item.status === "failed" || item.error || item.status === "incomplete") toolFailed = true;
  }

  async function* events() {
    try {
      yield* options.api.parseStream(options.response);
    } catch {
      // A socket reset while reading is not a safe-to-replay empty response.
      throw new ImageFailure("interrupted", phase);
    }
  }

  // Read lifecycle markers directly: partial_image can contain megabytes of
  // private data and must not go through the generic unknown-event logger.
  for await (const raw of events()) {
    const data = isRecord(raw.data) ? raw.data : {};
    const type = raw.event || (typeof data.type === "string" ? data.type : "");
    const event = parseCodexEvent({ event: type, data });
    const response = isRecord(data.response) ? data.response : {};
    if ("response" in event) {
      responseId = event.response.id ?? responseId;
      usage = event.response.usage ?? usage;
      if (Array.isArray(event.response.output)) event.response.output.forEach(inspectItem);
    }
    if (type === "response.refusal.delta" || type === "response.refusal.done") refused = true;
    if ("part" in event) inspectPart(event.part);
    if (event.type === "response.output_text.delta" || event.type === "response.output_text.done") text = true;
    if (type === "response.image_generation_call.in_progress" && phase === "waiting") phase = "in_progress";
    if (type === "response.image_generation_call.generating" || type === "response.image_generation_call.partial_image") {
      phase = "generating";
    }
    if (type === "response.image_generation_call.completed") phase = "completed";
    if (type === "response.image_generation_call.failed") toolFailed = true;
    if (event.type === "response.output_item.added" && event.item.type === "image_generation_call" && phase === "waiting") {
      phase = "in_progress";
    }
    if (event.type === "response.output_item.done") {
      inspectItem(data.item);
      const found = parseImageGenerationCall(event.item);
      if (found && !image) {
        image = found;
        imageId = event.item.id;
        phase = "result";
      }
    }
    const reason = isRecord(response.incomplete_details) ? response.incomplete_details.reason : undefined;
    if (reason === "content_filter") throw new ImageFailure("filtered", phase);
    if (refused) throw new ImageFailure("refused", phase);
    if (event.type === "error" || event.type === "response.failed" || response.error || data.error) {
      const error = extractCodexError(data);
      if (isImagePolicyError(error)) throw new ImageFailure("filtered", phase);
      if (phase !== "waiting" || image || text || toolFailed || usage.image_output_tokens) {
        throw new ImageFailure("tool_failed", phase);
      }
      if (["server_error", "server_is_overloaded", "temporarily_unavailable"].includes(error.code)) {
        throw new ImageFailure("unavailable", phase);
      }
      throw codexApiErrorFromEvent(error);
    }
    if (event.type === "response.incomplete" || response.status === "incomplete") {
      throw new ImageFailure("incomplete", phase);
    }
    if (response.status === "failed" || response.status === "cancelled") throw new ImageFailure("tool_failed", phase);
    if (event.type === "response.completed") {
      completed = true;
      const output = event.response.output;
      // Empty output is normal. A compact final item may repeat only the ID;
      // reuse an earlier result only for that same explicitly completed item.
      if (Array.isArray(output) && output.length) {
        const final = output.map(parseImageGenerationCall).find(Boolean);
        const same = imageId && output.some(item => isRecord(item) && item.type === "image_generation_call"
          && item.id === imageId && item.status === "completed" && item.result == null);
        image = final ?? (same ? image : null);
      }
      break;
    }
  }

  if (toolFailed) throw new ImageFailure("tool_failed", phase);
  if (!completed) throw new ImageFailure("interrupted", phase);
  if (!image) throw new ImageFailure(text ? "text_only" : "missing_result", phase);

  return {
    response: {
      created: Math.floor(Date.now() / 1000),
      data: [{
        b64_json: image.result,
        ...(image.revised_prompt !== undefined ? { revised_prompt: image.revised_prompt } : {}),
      }],
    },
    usage: { ...usage, image_request_succeeded: true },
    responseId,
  };
}

export function isImageGenerationRequest(value: unknown): value is ImageGenerationRequest {
  return ImageGenerationRequestSchema.safeParse(value).success;
}
