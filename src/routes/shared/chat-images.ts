import { randomBytes } from "node:crypto";
import type { Context } from "hono";
import { isRecord } from "../../translation/shared-utils.js";
import type { UsageInfo } from "../../translation/codex-event-extractor.js";
import { IMAGE_HOST_MODEL_CLIENT_ID as model } from "../../models/routable-model-resolver.js";
import { collectImageGenerationResponse, ImageGenerationEmptyResultError } from "./image-generation.js";
import type { FormatAdapter, FormatCollectTranslatorOptions } from "./proxy-handler-types.js";

export const chatImagePath = "/v1/images/preview";
const maxBytes = 16 * 1024 * 1024;
const retention = 60 * 60 * 1000;
const images = new Map<string, { data: Buffer; mime: string; expires: number; responseId?: string; timer: NodeJS.Timeout }>();
const responseImages = new Map<string, string>();
let retainedBytes = 0;

// A URL is a temporary read capability. Never derive the origin from Host or
// forwarded headers, and never fetch a URL supplied by a conversation.
export function imageOrigin(): string {
  const value = process.env.IMAGE_CHAT_PUBLIC_ORIGIN?.trim();
  if (!value) return "";
  const url = new URL(value);
  if (url.protocol !== "https:" || url.origin !== value.replace(/\/$/, "")) {
    throw new Error("IMAGE_CHAT_PUBLIC_ORIGIN must be an HTTPS origin");
  }
  return url.origin;
}

function discard(key: string) {
  const entry = images.get(key);
  if (!entry) return;
  clearTimeout(entry.timer);
  if (entry.responseId) responseImages.delete(entry.responseId);
  retainedBytes -= entry.data.length;
  images.delete(key);
}

function lookup(key: string) {
  const entry = images.get(key);
  if (entry && entry.expires > Date.now()) return entry;
  if (entry) discard(key);
}

export function previewImage(c: Context): Response {
  const entry = lookup(c.req.query("id") ?? "");
  const headers = {
    "Cache-Control": "private, no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; sandbox",
  };
  if (!entry) return new Response(null, { status: 404, headers });
  return new Response(new Uint8Array(entry.data), { headers: { ...headers, "Content-Type": entry.mime } });
}

function publishImage(base64: string, origin: string, responseId?: string): string {
  if (base64.length > Math.ceil(maxBytes / 3) * 4) throw new Error("Image too large for chat delivery");
  const data = Buffer.from(base64, "base64");
  const mime = data.subarray(0, 8).toString("hex") === "89504e470d0a1a0a" ? "image/png"
    : data.subarray(0, 3).toString("hex") === "ffd8ff" ? "image/jpeg"
    : data.toString("ascii", 0, 4) === "RIFF" && data.toString("ascii", 8, 12) === "WEBP" ? "image/webp" : "";
  if (!mime || data.length > maxBytes || data.toString("base64") !== base64) {
    throw new Error("Invalid upstream image data");
  }
  if (!origin) return `data:${mime};base64,${base64}`;
  for (const oldest of images.keys()) {
    if (retainedBytes + data.length <= 256 * 1024 * 1024 && images.size < 512) break;
    discard(oldest);
  }
  const key = randomBytes(32).toString("hex");
  const timer = setTimeout(() => discard(key), retention).unref();
  images.set(key, { data, mime, expires: Date.now() + retention, responseId, timer });
  if (responseId) responseImages.set(responseId, key);
  retainedBytes += data.length;
  return `${origin}${chatImagePath}?id=${key}`;
}

function fromCache(key: string): string {
  const entry = lookup(key);
  if (!entry) throw new Error("Previous image unavailable or expired. Please attach it again.");
  return `data:${entry.mime};base64,${entry.data.toString("base64")}`;
}

function reference(url: string, origin: string): string {
  const prefix = `${origin}${chatImagePath}?id=`;
  if (origin && url.startsWith(prefix)) return fromCache(url.slice(prefix.length));
  if (/^data:image\/(?:png|jpeg|webp);base64,/i.test(url)) return url;
  if (url.startsWith("https://") && !/[\s()]/.test(url)) return url;
  throw new Error("Attach a PNG, JPEG or WebP data URL or an HTTPS image URL.");
}

export type ImageProtocol = "chat" | "responses";

// Use the current turn and the nearest preceding generated image only. Never
// associate images by shared client key, model, channel or browser IP.
export function imageTurn(body: Record<string, unknown>, protocol: ImageProtocol, origin: string) {
  const input = protocol === "chat" ? body.messages : body.input;
  const turns = typeof input === "string" ? [{ role: "user", content: input }] : input;
  if (!Array.isArray(turns) || !turns.length) throw new Error("Expected an image prompt.");
  if (body.n !== undefined && body.n !== 1) throw new Error("Only one image per request is supported.");
  if (body.stream !== undefined && typeof body.stream !== "boolean") throw new Error("stream must be boolean");
  const last = turns.at(-1);
  if (!isRecord(last) || last.role !== "user") throw new Error("End the conversation with a user image prompt.");
  const parts = Array.isArray(last.content) ? last.content : [last.content];
  const texts: string[] = [];
  const refs: string[] = [];
  for (const part of parts) {
    if (typeof part === "string") texts.push(part);
    else if (isRecord(part) && (part.type === "text" || part.type === "input_text") && typeof part.text === "string") {
      texts.push(part.text);
    } else if (isRecord(part) && (part.type === "image_url" || part.type === "input_image")) {
      const value = isRecord(part.image_url) ? part.image_url.url : part.image_url;
      if (typeof value !== "string") throw new Error("Expected an image URL.");
      refs.push(reference(value, origin));
    } else throw new Error("Unsupported image prompt content.");
  }
  const prompt = texts.join("\n").trim();
  if (!prompt || prompt.length > 32768) throw new Error("Image prompt must contain 1–32768 characters.");
  if (!refs.length && typeof body.previous_response_id === "string" && body.previous_response_id) {
    if (!body.previous_response_id.startsWith("resp_")) throw new Error("Invalid previous image response ID.");
    refs.push(fromCache(responseImages.get(body.previous_response_id) ?? ""));
  }
  if (!refs.length) {
    const previous = turns.slice(0, -1).reverse().find(t => isRecord(t) && t.role === "assistant");
    const content = previous?.content;
    const text = Array.isArray(content) ? content.find(p => typeof p?.text === "string")?.text : content;
    const url = typeof text === "string" && text.startsWith("![image](") && text.endsWith(")")
      ? text.slice(9, -1) : "";
    if (url && (url.startsWith("data:image/") || (origin && url.startsWith(`${origin}${chatImagePath}?id=`)))) {
      refs.push(reference(url, origin));
    }
  }
  if (refs.length > 16 || refs.reduce((sum, url) => sum + url.length, 0) > 32 * 1024 * 1024) {
    throw new Error("Too many or too large image references.");
  }
  const instructions: string[] = [];
  if (typeof body.instructions === "string") instructions.push(body.instructions);
  for (const turn of turns) {
    if (turn?.role !== "system" && turn?.role !== "developer") continue;
    if (typeof turn.content === "string") instructions.push(turn.content);
    else if (Array.isArray(turn.content)) {
      for (const part of turn.content) if (typeof part?.text === "string") instructions.push(part.text);
    }
  }
  const context = instructions.join("\n");
  if (context.length > 32768) throw new Error("Image instructions too long.");
  return { model, prompt, instructions: context, size: body.size,
    ...(refs.length ? { images: refs.map(image_url => ({ image_url })) } : {}) };
}

// Host and image-tool usage are separate on the wire. Count each once, never
// estimate output tokens by tokenizing a Markdown link or the encoded image.
function usageFor(protocol: ImageProtocol, usage: UsageInfo) {
  const input = usage.input_tokens + (usage.image_input_tokens ?? 0);
  const output = usage.output_tokens + (usage.image_output_tokens ?? 0);
  const inputDetails = { cached_tokens: usage.cached_tokens ?? 0, image_tokens: usage.image_input_tokens ?? 0 };
  const outputDetails = { reasoning_tokens: usage.reasoning_tokens ?? 0, image_tokens: usage.image_output_tokens ?? 0 };
  return protocol === "chat"
    ? { prompt_tokens: input, completion_tokens: output, total_tokens: input + output,
        prompt_tokens_details: inputDetails, completion_tokens_details: outputDetails }
    : { input_tokens: input, output_tokens: output, total_tokens: input + output,
        input_tokens_details: inputDetails, output_tokens_details: outputDetails };
}

export function chatImageFormat(base: FormatAdapter, protocol: ImageProtocol, origin: string): FormatAdapter {
  const chat = protocol === "chat";
  const id = (chat ? "chatcmpl-" : "resp_") + randomBytes(24).toString("hex");
  const created = Math.floor(Date.now() / 1000);
  const item = { id: `msg_${randomBytes(16).toString("hex")}`, type: "message", role: "assistant" };
  const part = { type: "output_text", annotations: [] };
  const envelope = { id, object: "response", created_at: created, model, error: null, incomplete_details: null };
  const chatEnvelope = { id, model, created };
  async function collect(options: FormatCollectTranslatorOptions) {
    const result = await collectImageGenerationResponse(options);
    const image = (result.response as { data: { b64_json: string }[] }).data[0];
    if (!image?.b64_json) throw new ImageGenerationEmptyResultError();
    const text = `![image](${publishImage(image.b64_json, origin, chat ? undefined : id)})`;
    const usage = usageFor(protocol, result.usage);
    const message = { ...item, status: "completed", content: [{ ...part, text }] };
    const response = chat
      ? { ...chatEnvelope, object: "chat.completion", choices: [{ index: 0, finish_reason: "stop",
          message: { role: "assistant", content: text } }], usage }
      : { ...envelope, status: "completed", output: [message], usage };
    return { ...result, response, text, message };
  }
  let sequence = 0;
  const event = (type: string, data: object) =>
    `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: sequence++, ...data })}\n\n`;
  return {
    ...base,
    collectTranslator: collect,
    formatStreamError: chat ? base.formatStreamError : (_status, message) => event("response.failed", {
      response: { ...envelope, output: [], status: "failed", error: { code: "image_generation_failed", message } },
    }),
    async *streamTranslator(options) {
      const chunk = (delta: object, finish: string | null = null, usage?: object) =>
        `data: ${JSON.stringify({ ...chatEnvelope, object: "chat.completion.chunk",
          choices: [{ index: 0, delta, finish_reason: finish }], usage })}\n\n`;
      const pos = { output_index: 0, content_index: 0, item_id: item.id };
      if (chat) yield chunk({ role: "assistant" });
      else {
        const pending = { ...envelope, status: "in_progress", output: [] };
        yield event("response.created", { response: pending });
        yield event("response.in_progress", { response: pending });
      }
      const result = await collect(options);
      options.onUsage(result.usage);
      if (result.responseId) options.onResponseId(result.responseId);
      options.onResponseCompleted?.(result.responseId ?? undefined);
      if (!chat) {
        yield event("response.output_item.added", { output_index: 0, item: { ...item, status: "in_progress", content: [] } });
        yield event("response.content_part.added", { ...pos, part: { ...part, text: "" } });
      }
      for (let i = 0; i < result.text.length; i += 8192) {
        const delta = result.text.slice(i, i + 8192);
        yield chat ? chunk({ content: delta }) : event("response.output_text.delta", { ...pos, delta });
      }
      if (chat) {
        yield chunk({}, "stop", result.response.usage);
        yield "data: [DONE]\n\n";
      } else {
        yield event("response.output_text.done", { ...pos, text: result.text });
        yield event("response.content_part.done", { ...pos, part: result.message.content[0] });
        yield event("response.output_item.done", { output_index: 0, item: result.message });
        yield event("response.completed", { response: result.response });
      }
    },
  };
}
