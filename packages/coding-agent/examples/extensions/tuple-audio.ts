/**
 * Tuple live-audio extension (experimental — TUP-3948).
 *
 * Streams VAD-bounded speech segments from a running Tuple call and injects each
 * one into the conversation as a user message carrying the segment's WAV audio.
 * Paired with the cherry-picked multimodal-mimeType support (PR #3349), an
 * `ImageContent` with `mimeType: "audio/wav"` is forwarded to the model as an
 * `audio_url`/`input_audio` part — so a multimodal model (e.g. Gemma 4 on an
 * OpenAI-compatible server like oMLX) actually *hears* each utterance live.
 *
 * This is the non-MCP route: MCP can't push audio into a model (the Anthropic
 * protocol has no audio block; harnesses don't forward MCP audio as input_audio),
 * so we feed the model directly via injected user turns instead.
 *
 * Source: the `tuple transcription audio` NDJSON stream (one base64-WAV segment
 * per line). Requires a locally-built `tuple` CLI and a Tuple app build that
 * serves GET /call/:id/recording/audio (the TUP-3948 daemon changes).
 *
 * Load:   pi -e packages/coding-agent/examples/extensions/tuple-audio.ts
 * Use:    /tuple-listen   — start feeding the active call's audio to the model
 *         /tuple-stop     — stop
 *
 * Config (env vars, read when /tuple-listen runs):
 *   TUPLE_BIN   path to the tuple binary (default "tuple"; set to your built
 *               .../app/cli/bin/tuple if it isn't on PATH)
 *   TUPLE_ENV   prod | staging | dev (default "dev" — matches a Development build)
 *   TUPLE_CALL  call id (default "current")
 */

import { type ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import { createInterface, type Interface } from "node:readline";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

interface AudioSegment {
	user_id?: number;
	duration_ms?: number;
	sample_rate?: number;
	format?: string; // "wav"
	audio?: string; // base64-encoded WAV
}

export default function (pi: ExtensionAPI) {
	let child: ChildProcessWithoutNullStreams | null = null;
	let reader: Interface | null = null;
	let streaming = false;

	// Track whether the model is mid-run so injected segments queue instead of
	// throwing. sendUserMessage() with no deliverAs requires the agent to be idle.
	pi.on("agent_start", () => {
		streaming = true;
	});
	pi.on("agent_end", () => {
		streaming = false;
	});

	// Transcript-as-reference. Instead of letting the model see a growing chain of
	// its own past (utterance → transcript) turns — which it autoregressively
	// *continues*, running away into fabricated turns, and which grows unbounded on
	// a long/multi-party call — collapse the prior exchanges into one compact,
	// bounded transcript block carried as text on the current turn, and send only
	// `system + current`. No assistant-turn chain to extend (kills the runaway);
	// bounded context (no unbounded growth); recent transcript kept as reference;
	// only the current clip carries audio.
	const TRANSCRIPT_WINDOW = 40; // recent transcript lines kept as reference

	pi.on("context", (event) => {
		const msgs = event.messages as unknown as Array<Record<string, unknown>>;
		if (!Array.isArray(msgs) || msgs.length === 0) return;

		const textOf = (m: Record<string, unknown>): string => {
			const c = m?.content;
			if (typeof c === "string") return c;
			if (Array.isArray(c)) {
				return c
					.filter((p) => (p as { type?: string })?.type === "text")
					.map((p) => (p as { text?: string }).text ?? "")
					.join(" ");
			}
			return "";
		};

		// The current (last user) turn is the live task; its audio is preserved.
		let lastUserIdx = -1;
		for (let i = msgs.length - 1; i >= 0; i--) {
			if (msgs[i]?.role === "user") {
				lastUserIdx = i;
				break;
			}
		}
		if (lastUserIdx < 0) return;

		let lead = 0;
		while (lead < msgs.length && msgs[lead]?.role === "system") lead++;
		const systemMsgs = msgs.slice(0, lead);

		// Fold prior (utterance → transcript) exchanges into reference lines.
		const transcript: string[] = [];
		let speaker: string | null = null;
		for (let i = lead; i < lastUserIdx; i++) {
			const m = msgs[i];
			if (m?.role === "user") {
				const t = textOf(m).match(/user_id=([^\s)]+)/);
				speaker = t ? t[1] : null;
			} else if (m?.role === "assistant" && speaker !== null) {
				const line = textOf(m).trim();
				if (line) transcript.push(`[${speaker}] ${line}`.slice(0, 240));
				speaker = null;
			}
		}

		const refLines = transcript.slice(-TRANSCRIPT_WINDOW);
		const refText = refLines.length
			? `Call transcript so far (most recent ${refLines.length} utterances):\n${refLines.join("\n")}\n\n`
			: "";

		// Put the transcript reference in the SYSTEM message and keep the current
		// user turn UNCHANGED. The current turn's audio isn't in its content at
		// context-event time (pi merges the images onto the original message object
		// later), so reconstructing the message drops the audio — return the
		// original object instead. All prior chat turns are dropped.
		const cur = msgs[lastUserIdx];
		let sysOut = systemMsgs;
		if (refText) {
			if (systemMsgs.length > 0) {
				const lastSys = systemMsgs[systemMsgs.length - 1];
				sysOut = [
					...systemMsgs.slice(0, -1),
					{ ...lastSys, content: `${textOf(lastSys)}\n\n${refText}`.trimEnd() },
				];
			} else {
				sysOut = [{ role: "system", content: refText.trimEnd() }];
			}
		}

		return {
			messages: [...sysOut, cur] as unknown as typeof event.messages,
		};
	});

	function injectSegment(seg: AudioSegment) {
		if (!seg.audio) return;
		const who = seg.user_id ?? "unknown";

		// Keep the per-turn text minimal: the transcription instruction lives in the
		// system prompt. In history these read as a clean "utterance → transcript"
		// log (the assistant's past replies are the running transcript context),
		// rather than repeating an instruction whose audio gets stripped from history.
		pi.sendUserMessage(
			[
				{ type: "text", text: `(utterance from user_id=${who})` },
				// The cherry-picked provider maps mimeType audio/* → audio_url/input_audio.
				{ type: "image", data: seg.audio, mimeType: `audio/${seg.format ?? "wav"}` },
			],
			// Queue behind the current run when busy; trigger a fresh turn when idle.
			streaming ? { deliverAs: "followUp" } : undefined,
		);
	}

	function stop(notify: (msg: string, level?: "info" | "warning" | "error") => void) {
		if (reader) {
			reader.close();
			reader = null;
		}
		if (child) {
			child.kill("SIGTERM");
			child = null;
			notify("tuple-audio: stopped");
		}
	}

	pi.registerCommand("tuple-listen", {
		description: "Feed the active Tuple call's speech-segment audio to the model",
		handler: async (_args, ctx) => {
			if (child) {
				ctx.ui.notify("tuple-audio: already listening (use /tuple-stop first)", "warning");
				return;
			}

			const bin = process.env.TUPLE_BIN || "tuple";
			const env = process.env.TUPLE_ENV || "dev";
			const call = process.env.TUPLE_CALL || "current";

			try {
				child = spawn(bin, ["transcription", "audio", "--call", call], {
					env: { ...process.env, TUPLE_ENV: env },
				});
			} catch (err) {
				ctx.ui.notify(`tuple-audio: failed to spawn ${bin}: ${String(err)}`, "error");
				child = null;
				return;
			}

			child.on("error", (err) => {
				ctx.ui.notify(`tuple-audio: ${bin} error: ${err.message}`, "error");
				child = null;
			});
			child.on("exit", (code) => {
				if (code && code !== 0) {
					ctx.ui.notify(`tuple-audio: stream exited (code ${code})`, "warning");
				}
				child = null;
			});
			child.stderr.on("data", (d: Buffer) => {
				const line = d.toString().trim();
				if (line) ctx.ui.notify(`tuple-audio: ${line}`, "info");
			});

			reader = createInterface({ input: child.stdout });
			reader.on("line", (line) => {
				const trimmed = line.trim();
				if (!trimmed) return;
				let seg: AudioSegment;
				try {
					seg = JSON.parse(trimmed) as AudioSegment;
				} catch {
					return; // ignore non-JSON noise
				}
				injectSegment(seg);
			});

			ctx.ui.notify(`tuple-audio: listening to call "${call}" (env ${env}) — speak in Tuple`, "info");
		},
	});

	pi.registerCommand("tuple-stop", {
		description: "Stop feeding Tuple call audio to the model",
		handler: async (_args, ctx) => {
			if (!child) {
				ctx.ui.notify("tuple-audio: not listening", "warning");
				return;
			}
			stop((msg, level) => ctx.ui.notify(msg, level));
		},
	});

	// Tear down the subprocess if the session ends while still listening.
	pi.on("session_shutdown", () => {
		if (reader) reader.close();
		if (child) child.kill("SIGTERM");
		child = null;
		reader = null;
	});
}
