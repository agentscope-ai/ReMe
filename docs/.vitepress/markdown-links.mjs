// Keep code samples, prompt templates and inline literals byte-for-byte intact.
// The guides use inline Markdown links, plus HTML anchors and images in README.
export function mapMarkdownTargets(markdown, resolve) {
  return markdown.replace(
    /^([ \t]*)(`{3,}|~{3,})[^\n]*\n[\s\S]*?^\1\2[ \t]*$|(`+)[^`\n]+?\3|\]\(([^\s)]+)|\b(?:href|src)="([^"]+)"/gm,
    (match, indent, fence, ticks, link, attribute) => {
      if (fence || ticks) return match;
      if (link) return "](" + resolve(link);
      return match.slice(0, match.indexOf('"') + 1) + resolve(attribute) + '"';
    },
  );
}
