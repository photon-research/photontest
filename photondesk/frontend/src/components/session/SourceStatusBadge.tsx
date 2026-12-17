interface Props {
  status: "synced" | "saving" | "invalid" | "saved";
}

export default function SourceStatusBadge({ status }: Props) {
  const style =
    status === "synced" || status === "saved"
      ? "bg-emerald-800 text-white"
      : status === "saving"
        ? "bg-sky-800 text-white"
        : "bg-amber-800 text-white";
  const label =
    status === "synced"
      ? "Source synced"
      : status === "saving"
        ? "Saving..."
        : status === "saved"
          ? "Saved"
          : "Source invalid";
  return (
    <span className={`rounded px-1.5 py-0.5 text-mini font-medium ${style}`} data-testid="source-status-badge">
      {label}
    </span>
  );
}
