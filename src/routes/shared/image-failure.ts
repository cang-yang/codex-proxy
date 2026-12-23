import { isPolicyRejection, matchesPolicyRejection } from "../../proxy/policy-rejection.js";
import { CodexApiError } from "../../proxy/codex-types.js";
import { isEarlyServerError } from "../../proxy/error-classification.js";

const failures = {
  refused: [400, "The upstream refused this image request. Please revise the request."],
  filtered: [400, "Image generation was blocked by the upstream safety policy."],
  incomplete: [502, "The upstream marked this image response incomplete."],
  interrupted: [502, "The connection ended before image completion. The generation outcome is unknown."],
  text_only: [502, "Upstream returned no image_generation_call.result (text only). Please specify what to draw."],
  missing_result: [502, "Upstream returned no image_generation_call.result."],
  invalid_image: [502, "The returned image could not be decoded or exceeds the chat delivery limit."],
  tool_failed: [502, "The upstream image tool failed without a usable result."],
  unavailable: [503, "The upstream image service is temporarily unavailable."],
} as const;

export type ImageFailureReason = keyof typeof failures;
export type ImagePhase = "waiting" | "in_progress" | "generating" | "completed" | "result";

export class ImageFailure extends Error {
  constructor(
    readonly reason: ImageFailureReason,
    readonly phase: ImagePhase,
  ) {
    super(failures[reason][1]);
    this.name = "ImageFailure";
  }

  get status() { return failures[this.reason][0]; }

  get code() {
    if (this.reason === "filtered") return "content_policy_violation";
    if (this.reason === "refused") return "image_generation_refused";
    return "image_generation_failed";
  }

  toBody(attempts: number) {
    return { error: {
      type: this.status === 400 ? "invalid_request_error" : "server_error",
      message: this.message, code: this.code, param: null,
      reason: this.reason, phase: this.phase, attempts,
    } };
  }
}

export function classifyImageFailure(error: unknown): ImageFailure | null {
  if (error instanceof ImageFailure) return error;
  if (!(error instanceof CodexApiError)) return new ImageFailure("interrupted", "waiting");
  if (isImagePolicyError(error)) return new ImageFailure("filtered", "waiting");
  if (error.status === 503 || isEarlyServerError(error)) return new ImageFailure("unavailable", "waiting");
  if (error.status === 0) return new ImageFailure("interrupted", "waiting");
  // Keep quota, authentication and request validation on the normal paths.
  return null;
}

// Only match upstream error signals. Neither prompts nor normal assistant text
// should ever be classified as a safety decision.
export function isImagePolicyError(error: unknown): boolean {
  return isPolicyRejection(error) || matchesPolicyRejection(error, {
    errorCodes: [
      "content_policy_violation", "content_filter", "moderation_blocked",
      "safety_violation", "cyber_policy",
      "session_blocked_by_cyber_policy",
    ],
    messagePatterns: ["content policy", "safety policy", "safety system", "safety filter"],
  });
}
