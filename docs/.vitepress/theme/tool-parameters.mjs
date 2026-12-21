// Present the JSON Schema constructs used by the built-in Jobs. Validation stays with ReMe.
function types(field) {
  const variants = field.oneOf ?? field.anyOf;
  if (variants) return [...new Set(variants.flatMap(types))];
  if (field.type === "array") return types(field.items ?? {}).map(type => type + "[]");
  if (field.type) return [field.type].flat();
  const values = field.enum ?? (Object.hasOwn(field, "const") ? [field.const] : []);
  return values.length ? [...new Set(values.map(v => v === null ? "null" : typeof v))] : ["any"];
}

const choices = field => field.enum ?? (Object.hasOwn(field, "const") ? [field.const] : []);

function constraints(field, zh) {
  const notes = [];
  for (const [key, sign] of [["minimum", "≥"], ["maximum", "≤"], ["exclusiveMinimum", ">"], ["exclusiveMaximum", "<"]]) {
    if (key in field) notes.push(sign + " " + field[key]);
  }
  for (const [key, label] of [["Length", zh ? "字符数" : "Length"], ["Items", zh ? "元素数" : "Items"]]) {
    for (const [prefix, sign] of [["min", "≥"], ["max", "≤"]]) {
      const value = field[prefix + key];
      if (value !== undefined) notes.push(label + " " + sign + " " + value);
    }
  }
  if (field.pattern) notes.push((zh ? "匹配 " : "Pattern ") + field.pattern);
  if (field.items) {
    for (const note of constraints(field.items, zh)) notes.push((zh ? "每项 " : "Each item · ") + note);
  }
  return notes;
}

function condition(test, zh, otherwise) {
  const [key, field] = Object.entries(test.properties ?? {})[0] ?? [];
  if (field && choices(field).length) {
    return key + (otherwise ? " ≠ " : " = ") + choices(field).join(" / ");
  }
  if (field?.pattern === "\\S") {
    if (otherwise) return key + (zh ? " 为空或未提供" : " is blank or missing");
    return key + (zh ? " 含非空白字符" : " contains non-whitespace text");
  }
  const names = test.anyOf?.flatMap(item => item.required ?? []).join(zh ? " 或 " : " or ")
    ?? (test.required ?? []).join(" + ");
  if (zh) return (otherwise ? "未传入 " : "传入 ") + names;
  return names + (otherwise ? " omitted" : " supplied");
}

// A default action can be omitted by callers and still selects a parameter set.
export function parameterMode(schema) {
  return Object.keys(schema.properties ?? {}).find(key => {
    const field = schema.properties[key];
    return field.enum && (schema.required?.includes(key) || field.default !== undefined) &&
      schema.allOf?.some(rule => rule.if?.properties?.[key]);
  });
}

export function parameterRows(schema, zh, selected = undefined) {
  const mode = parameterMode(schema);
  return Object.entries(schema.properties ?? {}).map(([name, field]) => {
    const variants = field.oneOf ?? field.anyOf ?? [];
    const alternative = schema.anyOf?.some(option => option.required?.includes(name));
    const explicitMode = name === mode && selected !== undefined && selected !== field.default;
    let status = explicitMode || schema.required?.includes(name) ? "required" : alternative ? "alternative" : "optional";
    const hints = [];
    for (const rule of schema.allOf ?? []) {
      if (!rule.if) continue;
      const match = rule.if.properties?.[mode];
      const active = match && selected !== undefined;
      const branches = active ? [choices(match).includes(selected) ? "then" : "else"] : ["then", "else"];
      for (const branch of branches) {
        const target = rule[branch];
        if (!target) continue;
        const required = target.required?.includes(name);
        const forbidden = schema.not;
        const conflicts = forbidden?.required?.length === 1 && forbidden.required[0] === name &&
          forbidden.anyOf?.some(option => option.required?.every(key => target.required?.includes(key)));
        const excluded = conflicts || target.not?.required?.includes(name) ||
          target.not?.anyOf?.some(option => option.required?.includes(name));
        const exclusive = target.oneOf?.some(option => option.required?.includes(name));
        if (active) {
          if (exclusive) status = "exclusive";
          if (required) status = "required";
          if (excluded) status = "excluded";
          continue;
        }
        const changes = target.properties?.[name];
        if (!required && !excluded && !changes && !exclusive) continue;
        if (required || exclusive) status = "conditional";
        const when = condition(rule.if, zh, branch === "else");
        const allowed = changes && choices(changes);
        const result = exclusive ? (zh ? "二选一" : "choose exactly one") : required ? (zh ? "必填" : "required") : excluded ? (zh ? "不可用" : "unavailable")
          : allowed.length ? (zh ? "仅限 " : "only ") + allowed.join(" / ") : constraints(changes, zh).join(" · ");
        if (result) hints.push(zh ? when + "时，" + result : result + " when " + when);
      }
    }
    const limits = constraints(field, zh);
    for (const part of variants) {
      const notes = constraints(part, zh);
      if (notes.length) limits.push(types(part).join(" | ") + " " + notes.join(" · "));
    }
    return {
      name, status, types: types(field), values: choices(field).map(String),
      description: field.description ?? variants.find(v => v.description)?.description,
      defaultText: field.default === undefined ? undefined : JSON.stringify(field.default),
      limits, hints, children: field.properties ? field : field.items?.properties ? field.items : undefined,
    };
  });
}

export function alternatives(schema, zh) {
  return (schema.anyOf ?? []).filter(part => part.required?.length).map(part =>
    part.required.map(key => {
      const limits = constraints(part.properties?.[key] ?? {}, zh);
      return limits.length ? key + " (" + limits.join(", ") + ")" : key;
    }).join(" + "));
}
