#!/usr/bin/env bun

import * as fs from "fs/promises";
import * as path from "path";
import * as process from "process";
import { GenAI, resolveModelSpec, AskOptions } from "./GenAI";

/**
 * Pre-refactor: ONLY adds/removes blank lines using exact line anchors.
 *
 * The model must output:
 * <blankpatch>
 *   <insert after="EXACT_LINE" before="EXACT_LINE"/>
 *   <remove after="EXACT_LINE" before="EXACT_LINE"/>
 * </blankpatch>
 *
 * Matching is STRICT:
 * - Anchors must match entire lines EXACTLY, INCLUDING leading spaces/tabs.
 * - No regex, no trimming, no normalization.
 *
 * Semantics:
 * - insert: ensure >= 1 blank line between the matched anchors
 * - remove: ensure 0 blank lines between the matched anchors
 *
 * Safety:
 * - We only modify blank lines BETWEEN the two anchors.
 * - If there is any non-blank line between anchors, we skip that operation
 *   (anchors are likely not pointing at the intended adjacency boundary).
 */

type PatchOp = {
  kind: "insert" | "remove";
  after: string;  // exact line, including indentation
  before: string; // exact line, including indentation
};

const SYSTEM = [
  "You are a whitespace-only formatter for improving context condensation.",
  "",
  "You will be given a single source file as plain text.",
  "Your job is to propose edits that ONLY add/remove BLANK LINES.",
  "You MUST NOT change any non-blank line content, indentation, punctuation, or symbols.",
  "",
  "Goal: make the file form larger, more coherent 'semantic blocks' so that a later tool which splits on blank lines",
  "will keep related code together and avoid fragmenting one logical unit into many blocks.",
  "",
  "Semantic whitespace rules (language-agnostic):",
  "1) Do NOT place blank lines that split a single logical unit into multiple pieces.",
  "   - A 'logical unit' is a contiguous region that belongs together: a function/method, a class/module block,",
  "     a loop body, an if/else chain, a try/catch/finally region, or a multi-step computation that is clearly one pipeline.",
  "   - If blank lines appear inside such a unit and they do not clearly separate major phases, REMOVE them.",
  "",
  "2) DO place blank lines between major phases of work.",
  "   Examples of major phases:",
  "   - argument parsing / setup",
  "   - configuration / derived constants",
  "   - main loop / core algorithm",
  "   - post-processing / output saving",
  "   - optional diagnostics / plotting / logging sections",
  "",
  "3) Keep blank lines around clearly separated top-level units.",
  "   If there are multiple top-level definitions/sections one after another, ensure there is at least one blank line between them.",
  "",
  "4) Minimize consecutive blank lines.",
  "   - Never create more than ONE consecutive blank line anywhere.",
  "   - Prefer removing blank lines over adding them, unless adding improves separation between major phases.",
  "",
  "5) Be conservative: if uncertain, do nothing.",
  "   - Do not invent new separators that might change how the code is read.",
  "   - Only propose an edit when it clearly reduces fragmentation or clearly improves major-phase separation.",
  "",
  "Output ONLY a single <blankpatch>...</blankpatch> block with operations of the form:",
  '  <insert after="EXACT_LINE" before="EXACT_LINE"/>',
  '  <remove after="EXACT_LINE" before="EXACT_LINE"/>',
  "",
  "IMPORTANT MATCHING RULES:",
  "- The values of after= and before= MUST be exact, full-line copies from the file.",
  "- They must include leading spaces/tabs exactly as shown (indentation matters).",
  "- Do NOT use regex, wildcards, partial matches, or escaping tricks.",
  "",
  "Meaning:",
  "- <insert>: ensure there is at least one blank line between the matched anchors.",
  "- <remove>: ensure there are zero blank lines between the matched anchors.",
  "",
  "Do not output any commentary outside <blankpatch>.",
].join("\n");


function usage(): never {
  console.log("Usage: pre_refactor <file> [model]");
  console.log("");
  console.log("Example:");
  console.log("  pre_refactor mypkg/core.py g");
  process.exit(1);
}

function isBlank(line: string): boolean {
  return line.trim() === "";
}

function parseBlankPatch(xml: string): PatchOp[] {
  const m = xml.match(/<blankpatch\b[^>]*>[\s\S]*<\/blankpatch>/i);
  if (!m) return [];

  const block = m[0];
  const ops: PatchOp[] = [];

  // Self-closing tags only.
  const tagRe = /<(insert|remove)\b([^>]*)\/>/gi;
  let match: RegExpExecArray | null;
  while ((match = tagRe.exec(block)) !== null) {
    const kind = match[1].toLowerCase() as "insert" | "remove";
    const attrs = match[2] ?? "";

    const after = extractAttr(attrs, "after");
    const before = extractAttr(attrs, "before");
    if (after === null || before === null) continue;

    ops.push({ kind, after, before });
  }
  return ops;
}

function extractAttr(attrs: string, name: string): string | null {
  // name="..." or name='...'
  const re = new RegExp(`${name}\\s*=\\s*("([^"]*)"|'([^']*)')`, "i");
  const m = attrs.match(re);
  if (!m) return null;
  // NOTE: do NOT trim; anchors must match exactly (including leading spaces).
  return (m[2] ?? m[3] ?? "");
}

function findFirstExactLine(lines: string[], needle: string, start: number): number {
  for (let i = start; i < lines.length; i++) {
    if (lines[i] === needle) return i;
  }
  return -1;
}

function findNextNonEmptyExactLine(lines: string[], needle: string, start: number): number {
  for (let i = start; i < lines.length; i++) {
    if (isBlank(lines[i])) continue;
    if (lines[i] === needle) return i;
  }
  return -1;
}

type LocatedOp = PatchOp & { iAfter: number; iBefore: number };

function locateOps(lines: string[], ops: PatchOp[]): LocatedOp[] {
  const located: LocatedOp[] = [];

  for (const op of ops) {
    const iAfter = findFirstExactLine(lines, op.after, 0);
    if (iAfter < 0) continue;

    const iBefore = findNextNonEmptyExactLine(lines, op.before, iAfter + 1);
    if (iBefore < 0) continue;

    located.push({ ...op, iAfter, iBefore });
  }

  return located;
}

function applyLocatedOps(lines: string[], ops: LocatedOp[]): { lines: string[]; applied: number } {
  // Apply bottom-to-top by iAfter to avoid index drift.
  const sorted = [...ops].sort((a, b) => b.iAfter - a.iAfter);

  let applied = 0;
  const out = [...lines];

  for (const op of sorted) {
    const iAfter = op.iAfter;
    const iBefore = op.iBefore;

    if (iAfter < 0 || iBefore < 0) continue;
    if (iAfter >= out.length || iBefore >= out.length) continue;
    if (iBefore <= iAfter) continue;

    // Operate only on lines strictly between iAfter and iBefore.
    const betweenStart = iAfter + 1;
    const betweenEnd = iBefore - 1;

    if (betweenEnd < betweenStart) {
      // Adjacent non-empty lines.
      if (op.kind === "insert") {
        out.splice(iBefore, 0, "");
        applied++;
      }
      continue;
    }

    // If there is any non-blank content between anchors, skip for safety.
    for (let k = betweenStart; k <= betweenEnd; k++) {
      if (!isBlank(out[k])) {
        // Anchors are not pointing to a pure blank-line gap.
        // We refuse to touch code/comments.
        continue;
      }
    }

    // All lines between are blank (or at least not non-blank; enforced by loop above).
    const allBlank = (() => {
      for (let k = betweenStart; k <= betweenEnd; k++) {
        if (!isBlank(out[k])) return false;
      }
      return true;
    })();
    if (!allBlank) continue;

    if (op.kind === "insert") {
      // Already has >= 1 blank line (betweenEnd >= betweenStart).
      // No-op by design.
      continue;
    }

    // remove: delete all blank lines between anchors
    out.splice(betweenStart, betweenEnd - betweenStart + 1);
    applied++;
  }

  return { lines: out, applied };
}

async function main(): Promise<void> {
  const [, , fileArg, modelArg] = process.argv;
  if (!fileArg) usage();

  const filePath = path.resolve(process.cwd(), fileArg);
  const original = await fs.readFile(filePath, "utf8");

  // Preserve original line endings on write.
  const usesCRLF = original.includes("\r\n");
  const normalized = original.replace(/\r\n/g, "\n");
  const lines = normalized.split("\n");

  // Use repo model spec resolution; force LOW thinking for this whitespace pass.
  const baseSpec = resolveModelSpec(modelArg || "g");
  const blankModelSpec = `${baseSpec.vendor}:${baseSpec.model}:none`;

  const ai = await GenAI(blankModelSpec);

  const prompt = [
    "FILE PATH:",
    fileArg,
    "",
    "FILE CONTENTS (copy anchors exactly, including indentation):",
    normalized,
  ].join("\n");

  const replyRaw = await ai.ask(prompt, { system: SYSTEM, stream: false } as AskOptions);
  const reply = typeof replyRaw === "string"
    ? replyRaw
    : (replyRaw as any).messages?.map((m: any) => m.content).join("\n") ?? String(replyRaw);

  // DEBUG: see exactly what the model returned
  console.log("=== MODEL REPLY ===");
  console.log(reply);
  console.log("===================");

  const ops = parseBlankPatch(reply);
  if (ops.length === 0) {
    console.log("No <blankpatch> operations found. No changes made.");
    return;
  }

  const located = locateOps(lines, ops);
  if (located.length === 0) {
    console.log("No operations matched exact anchors in the file. No changes made.");
    console.log("Tip: anchors must match full lines EXACTLY, including indentation.");
    return;
  }

  const { lines: newLines, applied } = applyLocatedOps(lines, located);

  if (applied === 0 && newLines.join("\n") === normalized) {
    console.log("No changes needed.");
    return;
  }

  const finalText = usesCRLF ? newLines.join("\n").replace(/\n/g, "\r\n") : newLines.join("\n");
  await fs.writeFile(filePath, finalText, "utf8");

  console.log(`Applied ${applied} blank-line edit(s).`);
}

main().catch((err) => {
  console.error("Error:", err?.message ?? String(err));
  process.exit(1);
});


