import zh from "./zh.json" with { type: "json" };
import en from "./en.json" with { type: "json" };

export const messages = { zh, en };
export const languages = Object.keys(messages);
export const defaultLanguage = "zh";

export function nextLanguage(language) {
  return languages[(languages.indexOf(language) + 1) % languages.length];
}

// Substitute once so schema values containing braces stay literal.
const placeholder = /\{(\w+)\}/g;
export function format(template, values) {
  return template.replace(placeholder, (_, key) => {
    if (!Object.hasOwn(values, key)) throw new Error(`Missing value for {${key}} in ${template}`);
    return values[key];
  });
}

// Check the source dictionaries before publishing any generated pages.
export function validateMessages(catalogs) {
  function compare(reference, value, path) {
    if (typeof reference === "string") {
      if (typeof value !== "string" || !value.trim()) throw new Error(`Missing translation: ${path}`);
      const tokens = text => (text.match(placeholder) ?? []).sort().join(" ");
      if (tokens(reference) !== tokens(value)) throw new Error(`Mismatched placeholders: ${path}`);
      return;
    }
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      throw new Error(`Invalid translation group: ${path}`);
    }
    for (const key of Object.keys(reference)) compare(reference[key], value[key], path + "." + key);
    for (const key of Object.keys(value)) {
      if (!Object.hasOwn(reference, key)) throw new Error(`Unexpected translation: ${path}.${key}`);
    }
  }
  const reference = Object.values(catalogs)[0];
  for (const [language, catalog] of Object.entries(catalogs)) compare(reference, catalog, language);
}
