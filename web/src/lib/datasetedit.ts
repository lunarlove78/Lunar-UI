/** Selected caption edits use the same tag identity as imageops. */
export const tagKey = (tag: string): string => tag.replace(/_/g, " ").toLowerCase().trim().replace(/\s+/g, " ");
export function commaTags(text: string): string[] {
  return [...new Map(text.split(",").map((t) => t.trim()).filter(Boolean).map((t) => [tagKey(t), t])).values()];
}
export function captionDelta(before: string, after: string): { add: string[]; remove: string[] } {
  const old = commaTags(before), next = commaTags(after);
  const oldKeys = new Set(old.map(tagKey)), nextKeys = new Set(next.map(tagKey));
  return { add: next.filter((t) => !oldKeys.has(tagKey(t))), remove: old.filter((t) => !nextKeys.has(tagKey(t))) };
}
export function editCaption(text: string, add: string[], remove: string[]): string {
  const removed = new Set(remove.map(tagKey));
  const tags = text.split(",").map((t) => t.trim()).filter(Boolean).filter((t) => !removed.has(tagKey(t)));
  const keys = new Set(tags.map(tagKey));
  for (const tag of add) if (!keys.has(tagKey(tag))) { tags.push(tag); keys.add(tagKey(tag)); }
  return tags.join(", ");
}

/** Ranges follow the filtered grid, with Ctrl+Shift extending the selection. */
export function selectRels(rels: string[], current: ReadonlySet<string>, rel: string, anchor: string | null,
  ctrl: boolean, shift: boolean): Set<string> {
  if (shift) {
    const start = rels.indexOf(anchor ?? rel), end = rels.indexOf(rel);
    const range = rels.slice(Math.min(start < 0 ? end : start, end), Math.max(start, end) + 1);
    return new Set(ctrl ? [...current, ...range] : range);
  }
  if (!ctrl) return new Set([rel]);
  const next = new Set(current);
  if (next.has(rel)) next.delete(rel); else next.add(rel);
  return next;
}
