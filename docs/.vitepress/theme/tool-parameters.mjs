import { format } from "../i18n/index.mjs";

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

function constraints(field, labels) {
  const notes = [];
  for (const [key, sign] of [["minimum", "≥"], ["maximum", "≤"], ["exclusiveMinimum", ">"], ["exclusiveMaximum", "<"]]) {
    if (key in field) notes.push(sign + " " + field[key]);
  }
  for (const [key, label] of [["Length", labels.length], ["Items", labels.items]]) {
    for (const [prefix, sign] of [["min", "≥"], ["max", "≤"]]) {
      const value = field[prefix + key];
      if (value !== undefined) notes.push(label + " " + sign + " " + value);
    }
  }
  if (field.pattern) notes.push(format(labels.pattern, { pattern: field.pattern }));
  if (field.items) {
    for (const limit of constraints(field.items, labels)) notes.push(format(labels.item, { limit }));
  }
  return notes;
}

function condition(test, { common, parameters }, otherwise) {
  const [key, field] = Object.entries(test.properties ?? {})[0] ?? [];
  if (field && choices(field).length) {
    return key + (otherwise ? " ≠ " : " = ") + choices(field).join(" / ");
  }
  if (field?.pattern === "\\S") {
    return format(otherwise ? parameters.blank : parameters.nonBlank, { key });
  }
  const names = test.anyOf?.flatMap(item => item.required ?? []).join(` ${common.or} `)
    ?? (test.required ?? []).join(" + ");
  return format(otherwise ? parameters.absent : parameters.present, { names });
}

// A default action can be omitted by callers and still selects a parameter set.
export function parameterMode(schema) {
  return Object.keys(schema.properties ?? {}).find(key => {
    const field = schema.properties[key];
    return field.enum && (schema.required?.includes(key) || field.default !== undefined) &&
      (schema.oneOf?.some(branch => branch.properties?.[key]?.const !== undefined) ||
       schema.allOf?.some(rule => rule.if?.properties?.[key]));
  });
}

// Action schemas can use different constraints for the same field.
export function displayField(schema, name) {
  const common = schema.properties[name];
  if (Object.keys(common).length) return common;
  const branch = schema.oneOf?.find(row => row.required?.includes(name));
  return branch?.properties[name] ?? common;
}

export function parameterRows(schema, text, selected = undefined) {
  const labels = text.parameters;
  const mode = parameterMode(schema);
  const actions = mode ? schema.oneOf ?? [] : [];
  const branch = actions.find(row => row.properties?.[mode]?.const === selected);
  return Object.entries(schema.properties ?? {}).map(([name, original]) => {
    const field = name === mode ? original : branch?.properties?.[name] ?? displayField(schema, name);
    const variants = field.oneOf ?? field.anyOf ?? [];
    const alternative = schema.anyOf?.some(option => option.required?.includes(name));
    const explicitMode = name === mode && selected !== undefined && selected !== field.default;
    let status = explicitMode || schema.required?.includes(name) ? "required" : alternative ? "alternative" : "optional";
    const hints = [];
    if (actions.length && name !== mode) {
      if (branch) {
        if (!branch.properties[name]) status = "excluded";
        else if (branch.required?.includes(name)) status = "required";
      } else {
        for (const row of actions) {
          if (!row.required?.includes(name)) continue;
          status = "conditional";
          hints.push(format(labels.when, { condition: mode + " = " + row.properties[mode].const, result: labels.required }));
        }
      }
    }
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
        const when = condition(rule.if, text, branch === "else");
        let result;
        if (exclusive) result = labels.exclusive;
        else if (required) result = labels.required;
        else if (excluded) result = labels.excluded;
        else {
          const allowed = choices(changes);
          result = allowed.length ? format(labels.only, { values: allowed.join(" / ") }) : constraints(changes, labels).join(" · ");
        }
        if (result) hints.push(format(labels.when, { condition: when, result }));
      }
    }
    const limits = constraints(field, labels);
    for (const part of variants) {
      const notes = constraints(part, labels);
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

export function alternatives(schema, text) {
  return (schema.anyOf ?? []).filter(part => part.required?.length).map(part =>
    part.required.map(key => {
      const limits = constraints(part.properties?.[key] ?? {}, text.parameters);
      return limits.length ? key + " (" + limits.join(", ") + ")" : key;
    }).join(" + "));
}
