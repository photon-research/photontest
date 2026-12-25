// The last page of the evening run, at full width, as an Orders run shows its sheet.
import { useEffect, useState } from "react";
import { getEvening } from "@/api/settings";
import { OrderList } from "@/components/results/RtsTablesView";
import { errorText } from "@/utils/libraryFiles";

export default function EveningPage() {
  const [page, setPage] = useState<string | null>(null);
  useEffect(() => {
    const load = () => { getEvening().then((s) => setPage(s.page ?? "The evening run has made no page yet."), (e) => setPage(errorText(e))); };
    load();
    // The scheduler makes the next page while this one is open.
    window.addEventListener("focus", load);
    window.addEventListener("photondesk:open-evening", load);
    return () => { window.removeEventListener("focus", load); window.removeEventListener("photondesk:open-evening", load); };
  }, []);
  return <div className="h-full overflow-y-auto">{page !== null && <OrderList text={page} />}</div>;
}
