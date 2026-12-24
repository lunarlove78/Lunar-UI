/** Tag identity for My tags: spelling may use spaces or underscores. */
export function myTagKey(name: string): string {
  return name.trim().toLowerCase().replace(/_/g, " ");
}

/** The same name-bearing lines as the user-file parser, excluding malformed ones. */
export function myTagNames(text: string): Set<string> {
  const names = new Set<string>();
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const arrow = line.indexOf("=>");
    if (arrow >= 0) {
      const name = line.slice(0, arrow).trim();
      if (name && line.slice(arrow + 2).trim()) names.add(myTagKey(name));
    } else {
      const parts = line.split(",");
      if (parts.length <= 3 && parts[0].trim()) names.add(myTagKey(parts[0]));
    }
  }
  return names;
}
