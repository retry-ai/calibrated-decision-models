/**
 * The canonical student prompt (stage 06) — the text the student is
 * trained and evaluated on, and the shape the harness-replay stage must
 * reproduce byte-for-byte. Shared with stage 04b (paraphrase) so a
 * paraphrased row is rendered exactly like an original one.
 */
export function studentPrompt(s) {
  const options = s.options.map((o) => `- ${o.id}: ${o.name} — ${o.description}`).join("\n");
  return (
    `You are the dispatcher of a company's AI assistant. An incoming message must be routed to ` +
    `exactly one capability, or deferred to a human when nothing fits or the right choice cannot ` +
    `be determined from the message alone.\n\n` +
    `Message (from a ${s.message.senderRole}):\n"${s.message.text}"\n\n` +
    `Capabilities:\n${options}\n- defer: none of the above fits, or the message is too vague or ` +
    `ambiguous to choose confidently\n\n` +
    `Answer with the single best choice.`
  );
}
