import type { ComponentProps } from "react";
import "./number-field.css";

export default function NumberField({
  unit,
  ...input
}: Omit<ComponentProps<"input">, "type"> & { unit: string }) {
  return (
    <span className="number-field">
      <input type="number" inputMode="numeric" {...input} />
      <span>{unit}</span>
    </span>
  );
}
